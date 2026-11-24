"""Validate causal frame selection and the formats used by both policy consumers."""

from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from robojudo.video.latent_packet import VARIANTS, decode_packet, encode_packet
from robojudo.video.tram_worker import TramCalibration, TramVisionWorker
from robojudo.video.vision_source import Frame


@pytest.mark.parametrize("policy,age,idle,expected", [
    ("m0", .192, .07, True), ("m0", .212, .09, True),
    ("m0", .29, .17, True), ("m0", .301, .18, False),
    ("v8", .199, .08, True), ("v8", .201, .08, False),
])
def test_tram_receiver_budget_includes_update_wait_but_preserves_v8_limit(tmp_path, monkeypatch,
                                                                       policy, age, idle, expected):
    from robojudo.config.config_manager import ConfigManager
    from robojudo.controller.latent_ctrl import LatentCtrl
    from robojudo.controller.ctrl_cfgs import LatentCtrlCfg

    cfg = ConfigManager("g1_ufo_video_real_workstation" + ("_v8" if policy == "v8" else "")).get_cfg()
    configured = next(c for c in cfg.ctrl if c.ctrl_type == "LatentCtrl")
    z = np.zeros((1, 256), np.float32)
    z[0, 0] = 16
    np.save(tmp_path / "z.npy", z)
    np.save(tmp_path / "timestamps.npy", [0.])
    # Initialize without sockets or hardware, then supply one received reference.
    ctrl = LatentCtrl(LatentCtrlCfg(source="file", z_dir=str(tmp_path), variant="tram",
                                   max_age_seconds=configured.max_age_seconds,
                                   stale_seconds=configured.stale_seconds))
    ctrl.zs = None
    ctrl.capture_time, ctrl.received_time = 100 - age, 100 - idle
    monkeypatch.setattr(ctrl, "_poll_socket", lambda: None)
    monkeypatch.setattr("robojudo.controller.latent_ctrl.time.monotonic", lambda: 100.)
    data = ctrl.get_data()
    assert data["valid"] is expected
    assert (data["z"] is not None) is expected
    assert data["max_age_seconds"] == (.2 if policy == "v8" else .3)
    assert data["idle"] == pytest.approx(idle)


def test_camera_calibration_uses_the_actual_rgb_grid(tmp_path):
    path = tmp_path / "calibration.npz"
    values = dict(
        img_focal=610.0,
        img_center=[320.0, 240.0],
        world_cam_R=np.diag([1, -1, -1]),
        world_cam_T=[0.0, 1.0, 0.0],
        image_size=[640, 480],
    )
    np.savez(path, **values)
    calibration = TramCalibration(path)
    calibration.check_frame(np.empty((480, 640, 3), dtype=np.uint8))
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    assert calibration.rectify(rgb) is rgb
    with pytest.raises(ValueError, match="image_size"):
        calibration.check_frame(np.empty((640, 480, 3), dtype=np.uint8))
    values["world_cam_R"] = [np.eye(3), np.eye(3)]
    np.savez(path, **values)
    with pytest.raises(ValueError, match="fixed-camera"):
        TramCalibration(path)


def test_camera_rectification_matches_pinhole_grid(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "camera.npz"
    raw_matrix = np.array([[90., 0, 64], [0, 100., 48], [0, 0, 1.]])
    distortion = np.array([.1, -.04, .001, -.002, 0.])
    values = dict(img_focal=95., img_center=[64., 48.], world_cam_R=np.diag([1., -1., -1.]),
                  world_cam_T=[0., 1., 0.], image_size=[128, 96],
                  raw_camera_matrix=raw_matrix, distortion_coefficients=distortion)
    np.savez(path, **values)
    calibration = TramCalibration(path)
    rgb = np.random.default_rng(1).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    expected = cv2.undistort(rgb, raw_matrix, distortion, None,
                             np.array([[95., 0, 64.], [0, 95., 48.], [0, 0, 1.]]))
    actual = calibration.rectify(rgb)
    assert np.abs(actual.astype(float) - expected).mean() < .1
    assert not np.array_equal(actual, rgb)
    np.testing.assert_array_equal(calibration.rectify(rgb), actual)
    with pytest.raises(ValueError, match="image_size"):
        calibration.rectify(rgb.transpose(1, 0, 2))
    del values["distortion_coefficients"]
    np.savez(path, **values)
    with pytest.raises(ValueError, match="requires both"):
        TramCalibration(path)


def test_worker_uses_current_crop_and_source_time_even_when_some_inputs_are_skipped():
    worker = TramVisionWorker.__new__(TramVisionWorker)
    worker.calibration = SimpleNamespace(check_frame=lambda _: None, focal=np.float32(1), center=np.zeros(2))
    worker.preprocess_rgb = lambda rgb, box: {"img": rgb}
    worker.detector = SimpleNamespace(box=lambda rgb: [0, 0, 1, 1])
    worker.samples = deque(maxlen=16)
    worker.image_device = None
    worker.timing = {stage: deque() for stage in ("vimo", "detector", "postprocess")}
    worker.inference_mode = nullcontext
    primed = []
    worker.hmr = SimpleNamespace(prime_crop=lambda img: primed.append(int(img[0])))
    worker.capture_window = lambda model, batch: batch["img"][:, 0].tolist()
    worker._decode_latest = lambda crop_ids: (crop_ids, None, None)
    worker.pose = SimpleNamespace(push=lambda pose, *args: pose)
    worker.encoder = SimpleNamespace(push=lambda pose, timestamp: (pose, timestamp))
    for i in range(19):
        # As on a slower card: retain the newest available capture with no padding.
        frame = Frame(2 * i, np.array([2 * i]), 100 + i / 15, i / 15)
        output = worker.push(frame)
        if i < 15:
            assert output is None
        else:
            assert output == (list(range(2 * (i - 15), 2 * i + 1, 2)), i / 15)
    assert primed == list(range(0, 30, 2))


@pytest.mark.parametrize("with_root", [False, True])
def test_tram_packets_preserve_source_frame_and_root(with_root):
    assert VARIANTS == ("tcn", "tcn-gru", "tram")
    z = np.zeros(256, dtype=np.float32)
    z[217] = 16
    pose = np.array([0.3, 0.6, 0.8, 0, 0, 1, 0], dtype=np.float32)
    kwargs = dict(root_position=pose[:3], root_quaternion=pose[[6, 3, 4, 5]]) if with_root else {}
    wire = encode_packet(
        "tram", 37, 100, z, source_frame_id=37, sample_time=37 / 30, produced_time=100.025, session_id=567, **kwargs
    )
    result = decode_packet(wire)
    assert wire[:4] == (b"RZ03" if with_root else b"RZ02")
    assert result.variant == "tram" and result.capture_time == 100 and result.source_frame_id == 37
    assert result.produced_time == 100.025 and result.session_id == 567
    np.testing.assert_array_equal(result.z, z)
    if with_root:
        np.testing.assert_array_equal(result.root_position, kwargs["root_position"])
        np.testing.assert_array_equal(result.root_quaternion, kwargs["root_quaternion"])
    else:
        assert result.root_position is None and result.root_quaternion is None
