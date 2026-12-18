"""MT contract tests, no release files or robot required."""
from types import SimpleNamespace

import numpy as np
import pytest

from robojudo.estimation.ahrs_sensor import EstimatorProcess, EstimatorFault
from robojudo.estimation.h_feedback import MTFeedback, MT_UNAVAILABLE
from robojudo.estimation.mt_estimator import ARM, MT, verify


def test_require_pinned_manifest(tmp_path):
    (tmp_path / "interface.json").write_text('{"files": {}}')
    with pytest.raises(ValueError, match="Unrecognized"):
        verify(tmp_path)


def test_ambiguous_or_invalid_release():
    with pytest.raises(EstimatorFault):
        EstimatorProcess(h_release="H", mt_release="MT", joint_names=range(29))
    with pytest.raises(EstimatorFault):
        EstimatorProcess(mt_release="MT", joint_names=["duplicate"] * 29)


def test_mt_window_is_contiguous_and_precedes_stream():
    sensor = MTFeedback.__new__(MTFeedback)
    sensor.reset()
    packets = []

    def record(packet, width):
        packets.append(packet.copy())
        assert width == 8
        return MT_UNAVAILABLE

    sensor.exchange = record
    sample = SimpleNamespace(gyro=np.ones(3) * .01, force=np.array([0., 0., 9.81]),
                             q=np.arange(29), dq=-np.arange(29), timestamp=0.)
    for k in range(1, 400):
        sample.timestamp = k * .005
        sensor.step(sample, dict(count=k, ready=False))
    sensor.step(sample, dict(count=0, ready=False))
    for k in range(1, 601):
        sample.timestamp = 2 + k * .005
        sensor.step(sample, dict(count=k, ready=k == 600, R=np.eye(3)))
    assert len(packets) == 1 and packets[0].size == 1809
    np.testing.assert_allclose(packets[0][9:], .01)
    sample.timestamp += .005
    sensor.step(sample, dict(count=600, ready=True))
    np.testing.assert_array_equal(packets[1], np.r_[5.005, sample.gyro, sample.force, sample.q, sample.dq])
    sample.timestamp += .01
    with pytest.raises(ValueError, match="clock"):
        sensor.step(sample, dict(count=600, ready=True))


def test_moving_reference_joint_order_lever_and_support():
    estimator = MT.__new__(MT)
    estimator.r0 = np.eye(3)
    estimator.order = np.arange(29)[::-1]
    estimator.support, estimator.lost = False, 0
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    gyro, bias = np.array([0., 0., 2.]), np.array([0., 0., .02])
    p = (rot - estimator.r0) @ ARM
    v = rot @ np.cross(gyro - bias, ARM)
    row = np.r_[0., gyro, 1., 2., 3., np.arange(29), -np.arange(29)]

    def step(t, x):
        np.testing.assert_array_equal(x[:6], row[1:7])
        np.testing.assert_array_equal(x[6:35], np.arange(29)[::-1])
        np.testing.assert_array_equal(x[35:], -np.arange(29)[::-1])
        return p, v, rot, bias, status

    estimator.stream = SimpleNamespace(step=step)
    for status, valid in [(0, 0), (1, 1), (2, 1)] + [(0, 1)] * 10 + [(0, 0), (2, 0), (1, 1)]:
        row[0] += .005
        out = estimator.step(row)
        assert list(out[:2]) == [valid, status]
        np.testing.assert_allclose(out[3:], [0., 0., 0., 0., np.pi/2], atol=1.e-9)
    row[3] = np.nan
    with pytest.raises(ValueError):
        estimator.step(row)
    with pytest.raises(ValueError, match="calibration"):
        estimator.step(np.zeros(65))


def test_mt_snapshot_masks_stale_and_previous_epoch():
    from robojudo.estimation.ahrs_sensor import SNAPSHOT_SIZE, HEADER
    from contextlib import nullcontext

    p = EstimatorProcess.__new__(EstimatorProcess)
    p.position_source, p.epoch, p.max_age_s = "mt", 1, .1
    p.check = lambda: None
    raw = np.zeros(SNAPSHOT_SIZE + 8)
    for key in ("epoch", "ready", "samples"):
        raw[HEADER.index(key)] = 1
    raw[-8:] = [1., 2., 0., .5, .2, .1, .3, 1.25]

    class Shared:
        def get_lock(self):
            return nullcontext()

        def __getitem__(self, key):
            return raw[key]

    p.shared = Shared()
    result = p.latest(clock=lambda: .02)
    assert result["position_valid"] and not result["position_fault"]
    assert result["position_yaw"] == 1.25
    assert "h_valid" not in result
    np.testing.assert_array_equal(result["position_xy"], [.5, .2])
    assert p.latest(clock=lambda: .15)["position_xy"] is None
    p.epoch += 1
    assert p.latest(clock=lambda: .01)["position_xy"] is None
