"""Teacher reference semantics and integration, without robot/camera access."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from robojudo.config.config_manager import ConfigManager
from robojudo.deploy.models import CONTROL_MODELS, configure_policy_options, validate_reference
from robojudo.video.backends import backend_type
from robojudo.video.latent_packet import VARIANT_IDS, encode_packet, decode_packet
from robojudo.video.teacher import TeacherDecoderB, TeacherVisionWorker, FastTeacherVisionWorker
from robojudo.video.vision_source import Frame
from robojudo.video.vision_worker import _load_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def chain():
    package = ROOT / ".local/rgb_bfm/original_pipeline"
    if not (package / "models/g1_decoder_contact.pt").is_file():
        pytest.skip("Install original teacher package")
    torch.set_num_threads(1)
    return TeacherDecoderB(_load_bundle(package), "cpu")


def test_causal_decoder_raw_state_and_B_match_author(chain):
    chain.reset()
    torch.manual_seed(20261212)
    features = torch.randn(4, 1024) * .1
    indices = [0, 1, 5, 6]
    original = chain.bundle.Teacher(None, "cpu")
    with torch.inference_mode():
        motion = original.predict_from_feature(features, 1, 4)["motion"][0].numpy()
        quaternion = chain.to_quaternion(torch.from_numpy(motion[:, 3:9])).numpy()
    history = deque(maxlen=50)
    previous = None
    for row, index in enumerate(indices):
        pose = (motion[row, :3], quaternion[row], motion[row, 9:])
        if previous is None:
            history.extend([pose] * 50)
        else:
            history.extend([history[-1]] * (index - previous - 1))
            history.append(pose)
        z, pos, quat = chain.compute(features[row], index / 30)
        p, q, d = (np.stack(part) for part in zip(*history))
        raw = dict(fps=np.array([30]), root_trans=p, root_rot_quat=q, dof=d)
        expected_z = chain.bundle.encode_s(raw, np.arange(index - 49, index + 1) / 30)
        np.testing.assert_allclose(z, expected_z[-1], atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(pos, pose[0], atol=1e-6)
        np.testing.assert_allclose(quat, pose[1], atol=1e-6)
        np.testing.assert_allclose(chain.last_state["dof"], pose[2], atol=1e-6)
        assert chain.last_state["state"].shape == (64,)
        assert chain.last_state["privileged_state"].shape == (463,)
        assert np.linalg.norm(z) == pytest.approx(16, abs=1e-3)
        if previous is None:
            np.testing.assert_allclose(chain.last_state["state"][29:58], 0, atol=1e-6)
        previous = index
    assert chain.backward.session.get_providers() == ["CPUExecutionProvider"]
    assert not hasattr(chain, "contact") and not hasattr(chain, "postprocess")
    chain.reset()
    assert chain.last_state is None and not chain.motion_history


def test_teacher_rejects_invalid_features_and_time(chain):
    chain.reset()
    u = torch.zeros(1024)
    with pytest.raises(ValueError, match="feature"):
        chain.compute(u[None], 0.)
    with pytest.raises(ValueError, match="feature"):
        chain.compute(u + float("nan"), 0.)
    with pytest.raises(ValueError, match="timestamp"):
        chain.compute(u, 1 / 60)
    chain.compute(u, 0.)
    for t in (0., -1/30, 51/30):
        with pytest.raises(ValueError, match="timestamp"):
            chain.compute(u, t)
    chain.reset()


class FakeTeacher:
    def __init__(self):
        self.calls = []
        self.resets = 0
    def reset(self):
        self.resets += 1
    def compute(self, u, sample_time):
        self.calls.append(sample_time)
        z = np.zeros(256, np.float32); z[0] = 16
        return z, np.array([sample_time, 0, 1]), np.array([1., 0, 0, 0])


def bare_worker(cls, misses=()):
    w = object.__new__(cls)
    w.head = FakeTeacher()
    w.WINDOW = 4
    w.variant = "teacher"
    w.device = "cpu"
    w.torch = torch
    w.frame_count = w.result_count = w.resets = w.gap_samples = w.samples_skipped = 0
    w.first_capture_time = None
    w.person_loss_reported = False
    w.feature_seconds, w.tcam_seconds, w.backend_seconds = deque(), deque(), deque()
    w.reset_stream()
    w._feature = lambda f, **_: None if f.index in misses else torch.full((1024,), float(f.index))
    w._window_u = lambda: (torch.zeros(len(w.samples), 1024), torch.zeros(1, len(w.samples), 1024))
    return w


@pytest.mark.parametrize("cls", [TeacherVisionWorker, FastTeacherVisionWorker])
def test_teacher_same_frame_timestamps_hold_loss_reset_and_eof(cls):
    w = bare_worker(cls, misses=set(range(5, 15)))
    original_session = w.session_id
    refs = []
    frames = [Frame(i, None, 1000. + i / 30, i / 30) for i in range(19)]
    for batch in w.process(frames, finalize=False):
        sample, z, eof = batch[-1]
        root = w.last_root_reference
        refs.append((sample, z, eof, root))
        if z is not None:
            assert root[0] == sample.index
            if not sample.held:
                assert root[1][0] == pytest.approx(sample.sample_time)
                assert sample.captured_at == 1000 + sample.source_frame_id / 30
    assert [r[0].index for r in refs if r[1] is None and not r[2]] == [14]
    held = [r for r in refs if r[0].held]
    assert len(held) == 9 and all(r[0].source_frame_id == 4 for r in held)
    assert w.session_id != original_session and w.resets == 1
    assert not refs[-1][2] and refs[-1][0].index == 18
    tail = list(w.process((), finalize=True))
    assert tail[-1][-1][2] and tail[-1][-1][0].index == 18
    assert w.head.calls[0] == 0. and w.head.calls[-1] == pytest.approx(18/30)
    assert np.all(np.diff(w.head.calls) > 0)


@pytest.mark.parametrize("version", ["m0", "v8", "c-full4"])
@pytest.mark.parametrize("real", [False, True])
def test_teacher_config_capability_and_explicit_reference_budget(version, real):
    model = CONTROL_MODELS[version]
    validate_reference(model, "teacher")
    cfg = ConfigManager("g1_ufo_video_" + ("real_workstation" if real else "camera") + model.config_suffix).get_cfg()
    args = SimpleNamespace(policy_path=None, latent_variant="teacher", sensor_clock=None)
    configure_policy_options(cfg, args)
    latent = next(c for c in cfg.ctrl if c.ctrl_type == "LatentCtrl")
    assert latent.max_age_seconds == latent.stale_seconds == .5
    if hasattr(cfg, "visual_timeout_s"):
        assert cfg.visual_timeout_s == .5
    assert backend_type("teacher").outputs >= {"z", "root_quaternion", "root_position"}


def test_teacher_new_wire_id_root_pair_and_retired_ids():
    now = time.monotonic()
    z = np.zeros(256, np.float32); z[0] = 16
    packet = encode_packet("teacher", 7, now, z, root_position=[0, 0, 1], root_quaternion=[1, 0, 0, 0])
    out = decode_packet(packet)
    assert VARIANT_IDS["teacher"] == packet[4] == 5
    assert packet[:4] == b"RZ03" and out.variant == "teacher"
    np.testing.assert_array_equal(out.z, z)
    assert out.sequence == out.source_frame_id == 7 and out.capture_time == now
    for retired in (0, 2, 4):
        with pytest.raises(ValueError):
            decode_packet(packet[:4] + bytes([retired]) + packet[5:])


@pytest.mark.parametrize("real", [False, True])
def test_teacher_launcher_routes_real_and_sim(monkeypatch, tmp_path, real):
    from test_ufo_c_full4 import test_launchers_route_c_full4_and_same_frame_root
    test_launchers_route_c_full4_and_same_frame_root(monkeypatch, tmp_path, real, "teacher")


@pytest.mark.parametrize("version", ["v8", "c-full4"])
def test_teacher_socket_reference_reaches_heading_policy(chain, version):
    import socket
    import tempfile
    from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
    from robojudo.controller.latent_ctrl import LatentCtrl
    from robojudo.policy import policy_registry
    from test_ufo_v8_runtime import measured_sensor, policy_config

    chain.reset()
    z, position, quaternion = chain.compute(torch.zeros(1024), 0.)
    cfg = policy_config(version=version)
    policy = policy_registry.get(cfg.policy_type)(cfg)
    with tempfile.TemporaryDirectory(prefix="teacher-") as directory:
        path = str(Path(directory) / "ref.sock")
        controller = LatentCtrl(LatentCtrlCfg(source="socket", variant="teacher", socket_path=path,
                                             stale_seconds=.5, max_age_seconds=.5))
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                stamp = time.monotonic()
                sender.sendto(encode_packet("teacher", 49, stamp, z, session_id=71,
                                             source_frame_id=49, sample_time=49/30,
                                             root_position=position, root_quaternion=quaternion), path)
                source = controller.get_data()
                assert source["valid"] and source["capture_time"] == stamp
                np.testing.assert_array_equal(source["root_quaternion"], quaternion)
                sensor = measured_sensor(policy)
                policy.update_sensor(sensor)
                policy.anchor(sensor, source)
                obs, extras = policy.get_observation(None, {"LatentCtrl": source})
                np.testing.assert_array_equal(obs[-256:], z)
                assert extras["command_yaw_rad"] == pytest.approx(0)
                action = policy.get_action(obs)
                assert action.shape == (29,) and np.isfinite(action).all()
                sender.sendto(encode_packet("teacher", 50, time.monotonic(), np.zeros(256, np.float32),
                                             session_id=71, person_lost=True), path)
                lost = controller.get_data()
                assert lost["person_lost"] and not lost["valid"] and lost["root_quaternion"] is None
        finally:
            controller.shutdown()


@pytest.mark.parametrize("cls", [TeacherVisionWorker, FastTeacherVisionWorker])
def test_teacher_pads_first_frame_and_context_is_past_only(cls):
    w = bare_worker(cls)
    seen = []
    def window():
        seen.append((w.samples[-1].index, [s.feature[0].item() for s in w.samples],
                     [c[0].item() for c in w.context]))
        return torch.zeros(w.WINDOW, 1024), None
    w._window_u = window
    frames = [Frame(i, None, 1000+i/30, i/30) for i in (0, 1, 5)]
    batches = list(w.process(frames, finalize=False))
    assert [b[-1][0].index for b in batches] == [0, 1, 5]
    assert seen == [(0, [0, 0, 0, 0], []), (1, [0, 0, 0, 1], []), (5, [1, 1, 1, 5], [.75])]
    assert w.gap_samples == 3
    assert batches[-1][-1][0].captured_at == 1000 + 5/30


def test_teacher_constructor_does_not_load_contact_or_postprocess(monkeypatch):
    import builtins
    package = ROOT / ".local/rgb_bfm/original_pipeline"
    if not package.exists():
        pytest.skip("Install original teacher package")
    bundle = _load_bundle(package)
    monkeypatch.setattr(bundle, "Teacher", lambda *_a: pytest.fail("Combined contact Teacher loaded"))
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name.startswith("postprocess"):
            pytest.fail("Teacher imported contact/IK postprocessing")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    head = TeacherDecoderB(bundle, "cpu")
    z, _, _ = head.compute(torch.zeros(1024), 0.)
    assert np.isfinite(z).all()


@pytest.mark.parametrize("cls", [TeacherVisionWorker, FastTeacherVisionWorker])
def test_teacher_large_gap_resets_then_restarts_without_waiting(cls):
    w = bare_worker(cls)
    first = list(w.process([Frame(0, None, 1000., 0.)], finalize=False))
    session = w.session_id
    second = list(w.process([Frame(80, None, 1003., 80/30)], finalize=False))
    assert first[0][-1][0].index == 0 and second[0][-1][0].index == 80
    assert w.session_id != session and w.resets == 1
    assert all(s.source_frame_id == 80 for s in w.samples)
