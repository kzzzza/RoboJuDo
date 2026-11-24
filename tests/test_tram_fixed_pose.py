"""Stationary camera observability, rejection of false floors, and per-frame poses."""

import numpy as np
import pytest

from robojudo.video.tram_fixed_pose import FixedPoseEstimator
from robojudo.video.vision_source import Frame, LatestFrameSource


def stationary(up=(0., -1., 0.)):
    return np.tile(np.array(up) * 9.81, (100, 1)), np.zeros((100, 3))


def estimator():
    return FixedPoseEstimator(np.diag([1., -1., -1.]), [2., 1., 3.])


def test_online_tilt_converges_without_inventing_horizontal_position_or_yaw():
    est = estimator()
    angle = np.deg2rad(2.)
    up = np.array([-np.sin(angle), -np.cos(angle), 0.])
    acc, gyro = stationary(up)
    first = est.update(1., acc, gyro)
    for i in range(1, 301):
        pose = est.update(1 + i / 30., acc, gyro)
    np.testing.assert_allclose(pose.rotation[1], up, atol=.0003)
    np.testing.assert_allclose(pose.rotation[2], [0, 0, -1], atol=1e-12)
    np.testing.assert_array_equal(pose.translation, [2., 1., 3.])
    np.testing.assert_allclose(pose.rotation.T @ pose.rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(pose.rotation) == pytest.approx(1.)
    assert pose.height_source == "initial_calibration" and pose.gravity_updated
    # A capture may be in the latest-frame queue while the next estimate advances.
    np.testing.assert_array_equal(first.rotation, np.diag([1., -1., -1.]))
    assert not pose.rotation.flags.writeable and not pose.translation.flags.writeable


@pytest.mark.parametrize("condition", ["absent", "nan", "accelerating", "rotating", "large_tilt"])
def test_bad_or_moving_imu_keeps_last_calibration(condition):
    est = estimator()
    acc, gyro = stationary()
    if condition == "absent":
        acc, gyro = acc[:0], gyro[:0]
    elif condition == "nan":
        acc[0, 0] = np.nan
    elif condition == "accelerating":
        acc *= 1.2
    elif condition == "rotating":
        gyro[:, 0] = .2
    else:
        acc, gyro = stationary((0, 0, -1))
    pose = est.update(10., acc, gyro)
    assert not pose.gravity_updated
    np.testing.assert_array_equal(pose.rotation, np.diag([1., -1., -1.]))
    assert pose.translation[1] == 1.
    with pytest.raises(ValueError, match="timestamp"):
        est.update(9., acc, gyro)


def test_floor_requires_repeated_wide_horizontal_support():
    est = estimator()
    rng = np.random.default_rng(4)
    floor = np.column_stack([rng.uniform(-1, 1, 1000), rng.normal(1.04, .002, 1000),
                             rng.uniform(1, 3, 1000)])
    acc, gyro = stationary()
    for i in range(2):
        pose = est.update(1 + i * .5, acc, gyro, floor)
        assert pose.translation[1] == 1.
    pose = est.update(2., acc, gyro, floor)
    assert 1. < pose.translation[1] < 1.04 and pose.height_source == "depth_floor"
    saved = pose.translation.copy()
    # A vertical wall can have a narrow strip at camera height; it is not floor.
    wall = floor.copy()
    wall[:, 1] = rng.uniform(.89, 1.11, len(wall))
    wall[:, 2] = 3.
    for i in range(5):
        pose = est.update(3 + i * .5, acc, gyro, wall)
    np.testing.assert_array_equal(pose.translation, saved)
    pose = est.update(6., acc, gyro, np.empty((0, 3)))
    np.testing.assert_array_equal(pose.translation, saved)


def test_latest_queue_keeps_the_pose_of_its_rgb_even_when_frames_drop():
    est = estimator()
    acc, gyro = stationary()
    frames = [Frame(i, np.array([i]), 100 + i, i, est.update(10 + i, acc, gyro)) for i in range(20)]
    source = LatestFrameSource(frame for frame in frames)
    source.thread.join(timeout=2.)
    try:
        result = list(source)
        assert len(result) == 1 and result[0].index == 19
        assert result[0].camera_pose.device_time_s == 29
        assert result[0].rgb[0] == 19 and source.dropped == 19
    finally:
        source.close()


def test_tram_decodes_body_and_feet_with_same_current_camera_pose():
    from types import SimpleNamespace
    from robojudo.video.tram_worker import TramVisionWorker
    torch = pytest.importorskip("torch")

    worker = TramVisionWorker.__new__(TramVisionWorker)
    worker.auto_calibration = None
    worker.calibration = SimpleNamespace(rotation=np.eye(3), translation=np.zeros(3))
    worker.current_camera_pose = estimator().update(3., *stationary())
    worker.teacher = SimpleNamespace(head=lambda row: torch.zeros(1, 29))
    worker.static = lambda a, b: torch.zeros(1)
    received = []
    worker.world_pose = lambda raw, r, t: received.append((r, t))
    worker.feet = lambda raw, r, t: received.append((r, t))
    features = {key: torch.zeros(shape) for key, shape in dict(trans_full=(16, 3),
                pred_rotmat=(16, 24, 3, 3), pred_shape=(16, 10), pred_pose=(16, 144),
                decoder_layer6=(16, 1024), motion_hidden=(16, 384)).items()}
    worker._decode_latest(features)
    assert len(received) == 2
    for rotation, translation in received:
        np.testing.assert_array_equal(rotation, worker.current_camera_pose.rotation)
        np.testing.assert_array_equal(translation, worker.current_camera_pose.translation)
