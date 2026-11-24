"""Camera/world conventions and initialization lifetime for uncalibrated TRAM."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robojudo.video.tram_auto_camera import AutoFixedCalibration

YUP_TO_ZUP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def world_pose(raw, r, t):
    return np.r_[YUP_TO_ZUP @ (r @ raw['root'] + t),
                 Rotation.from_matrix(YUP_TO_ZUP @ r @ raw['orientation']).as_quat(), np.zeros(29)]


def feet(raw, r, t):
    return (raw['feet'] @ r.T + t)[:, 1]


def sample(pitch=20., roll=10., yaw=40., height=1.2):
    camera_r = Rotation.from_euler('xz', [pitch, roll], degrees=True).as_matrix() @ np.diag([1., -1., -1.])
    camera_t = np.array([0., height, 0.])
    # Synthetic person is upright in a known world. Turning changes heading, not vertical.
    root = np.array([0., .85, -3.])
    return dict(root=camera_r.T @ (root - camera_t),
                orientation=camera_r.T @ YUP_TO_ZUP.T @ Rotation.from_euler('z', yaw, degrees=True).as_matrix(),
                feet=(np.array([[-.1, 0., -3.], [.1, 0., -3.]]) - camera_t) @ camera_r)


def initialize(cal, raw):
    for _ in range(cal.sample_count - 1):
        assert not cal.observe(raw, world_pose, feet)
    assert cal.observe(raw, world_pose, feet)


@pytest.mark.parametrize('shape', [(480, 640), (640, 480), (720, 1280)])
def test_intrinsics_follow_actual_rotated_frame_and_size_changes_rejected(shape):
    cal = AutoFixedCalibration()
    rgb = np.zeros((*shape, 3), np.uint8)
    assert cal.rectify(rgb) is rgb
    assert cal.focal == pytest.approx(np.hypot(*shape))
    np.testing.assert_array_equal(cal.center, np.array(shape[::-1]) / 2)
    with pytest.raises(ValueError, match='image_size'):
        cal.rectify(np.zeros((48, 64, 3), np.uint8))


@pytest.mark.parametrize('pitch,roll,yaw', [(0, 0, 0), (20, 10, 40), (-30, -15, 170), (10, 90, -90)])
def test_upright_initialization_recovers_gravity_and_floor_without_height_input(pitch, roll, yaw):
    raw = sample(pitch, roll, yaw)
    cal = AutoFixedCalibration()
    initialize(cal, raw)
    np.testing.assert_allclose(cal.rotation @ cal.rotation.T, np.eye(3), atol=1e-7)
    assert np.linalg.det(cal.rotation) == pytest.approx(1.)
    actual = world_pose(raw, cal.rotation, cal.translation)
    np.testing.assert_allclose(Rotation.from_quat(actual[3:7]).as_matrix()[:, 2], [0, 0, 1], atol=1e-7)
    np.testing.assert_allclose(feet(raw, cal.rotation, cal.translation), [0, 0], atol=1e-7)
    assert actual[2] == pytest.approx(.85)
    assert cal.translation[1] == pytest.approx(1.2)


def test_completed_estimate_survives_loss_and_subsequent_lean_or_jump():
    raw = sample()
    cal = AutoFixedCalibration()
    initialize(cal, raw)
    original = cal.report()
    cal.reset()
    assert cal.observe(sample(45, 30, 120, 3), world_pose, feet)
    assert cal.report() == original
    # Actual motion is kept; feet are not flattened on every frame.
    moved = dict(raw, root=raw['root'] + .3 * raw['orientation'][:, 2],
                 feet=raw['feet'] + .3 * raw['orientation'][:, 2])
    np.testing.assert_allclose(feet(moved, cal.rotation, cal.translation), [.3, .3], atol=1e-7)


def test_incomplete_initialization_is_discarded_on_track_reset():
    cal = AutoFixedCalibration()
    for _ in range(8):
        assert not cal.observe(sample(height=5), world_pose, feet)
    cal.reset()
    initialize(cal, sample(height=1.2))
    assert cal.translation[1] == pytest.approx(1.2)


def test_worker_does_not_emit_until_world_initialized_and_resets_only_pending_camera():
    import torch
    from robojudo.video.tram_worker import TramVisionWorker
    worker = TramVisionWorker.__new__(TramVisionWorker)
    worker.auto_calibration = worker.calibration = AutoFixedCalibration()
    worker.current_camera_pose = None
    worker.teacher = SimpleNamespace(head=lambda row: torch.zeros(1, 29))
    worker.static = lambda *args: np.zeros((1, 6))
    raw = sample()
    worker.world_pose = lambda _, r, t: world_pose(raw, r, t)
    worker.feet = lambda _, r, t: feet(raw, r, t)
    features = {key: torch.zeros(shape) for key, shape in dict(trans_full=(16, 3),
                pred_rotmat=(16, 24, 3, 3), pred_shape=(16, 10), pred_pose=(16, 144),
                decoder_layer6=(16, 1024), motion_hidden=(16, 384)).items()}
    for _ in range(worker.auto_calibration.sample_count - 1):
        assert worker._decode_latest(features) is None
    pose, prob, soles = worker._decode_latest(features)
    assert pose[2] == pytest.approx(.85)
    np.testing.assert_allclose(soles, [0, 0], atol=1e-7)
    worker.samples = []
    worker.hmr = worker.detector = worker.pose = worker.encoder = SimpleNamespace(reset=lambda: None)
    worker.reset()
    assert worker.auto_calibration.ready
