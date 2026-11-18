"""V7 contract tests against the unmodified supplied runtime and real weights."""

import importlib
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from robojudo.config.config_manager import ConfigManager
from robojudo.policy.ufo_v7_policy import RootAlignment, UfoV7Policy
from robojudo.video.latent_packet import PACKET_BYTES, ROOT_PACKET_BYTES, decode_packet, encode_packet
from robojudo.video.model_assets import V7_DIR, estimator_modules, load_root_head
from robojudo.video.v7_estimator import (
    SNAPSHOT_SIZE,
    DeviceTickClock,
    EstimatorFault,
    EstimatorProcess,
    SensorEngine,
    SensorResampler,
    SensorSample,
)

torch.set_num_threads(1)
ASSETS = pytest.mark.skipif(not (V7_DIR / "actor.pt").exists(), reason="Install verified V7 assets")


def reference(frame=0, position=None, quaternion=None):
    z = np.zeros(256, np.float32)
    z[0] = 16
    return dict(
        session_id=9,
        frame_id=frame,
        sample_time=frame / 30.0,
        z=z,
        root_position=np.zeros(3) if position is None else np.asarray(position),
        root_quaternion=np.array([1.0, 0, 0, 0]) if quaternion is None else np.asarray(quaternion),
    )


def sample(t, value=0.0):
    return SensorSample(t, 100 + t, np.full(29, value), np.zeros(29), np.zeros(3), np.array([0.0, 0, 9.81]))


def test_atomic_packet_legacy_compatible():
    source = reference()
    old = encode_packet("tcn-gru", 0, 100.0, source["z"], produced_time=100.1)
    packet = encode_packet(
        "tcn-gru",
        0,
        100.0,
        source["z"],
        produced_time=100.1,
        root_position=[1, 2, 3],
        root_quaternion=[1, 0, 0, 0],
        session_id=9,
    )
    assert len(old) == PACKET_BYTES and len(packet) == ROOT_PACKET_BYTES
    assert old[:4] == b"RZ02" and packet[:4] == b"RZ03"
    assert decode_packet(old).root_position is None
    item = decode_packet(packet)
    assert item.session_id == 9
    np.testing.assert_array_equal(item.z, decode_packet(old).z)
    np.testing.assert_array_equal(item.root_position, [1, 2, 3])
    for invalid in (packet[:-1], packet + bytes(1), old + bytes(28)):
        with pytest.raises(ValueError):
            decode_packet(invalid)
    with pytest.raises(ValueError):
        encode_packet("tcn", 0, 100.0, source["z"], root_position=[0, 0, 0], root_quaternion=[1, 0, 0, 0])


@pytest.mark.parametrize("period", [0.002, 0.005])
def test_sensor_native_and_resampled(period):
    resampler = SensorResampler()
    rows = []
    for i in range(101):
        rows.extend(resampler.push(sample(i * period, i * period * 2)))
    np.testing.assert_allclose(np.diff([v.timestamp for v in rows]), 0.005, atol=1e-12)
    np.testing.assert_allclose([v.q[0] for v in rows], [v.timestamp * 2 for v in rows], atol=1e-12)
    assert len(rows) == round(period * 100 / 0.005) + 1


@pytest.mark.parametrize("delta", [0, -0.005, 0.010, 0.004, 0.001])
def test_resampler_refuses_repeats_loss_and_unsupported_rate(delta):
    resampler = SensorResampler()
    resampler.push(sample(0))
    resampler.push(sample(0.005))
    with pytest.raises(EstimatorFault):
        resampler.push(sample(0.005 + delta))


def test_device_wrap_and_invalid_values():
    clock = DeviceTickClock()
    assert clock.convert(0xFFFFFFFE) == 0
    assert clock.convert(3) == 0.005
    with pytest.raises(EstimatorFault):
        clock.convert(3)
    bad = sample(0)
    bad.q[0] = np.nan
    with pytest.raises(EstimatorFault):
        SensorResampler().push(bad)


def test_se3_alignment_same_packet_no_redifferencing_and_yaw_wrap():
    R = Rotation.from_euler("z", 179, degrees=True).as_matrix()
    estimate = dict(R=R, p=np.array([3.0, -2.0, 0.8]))
    anchor = RootAlignment(estimate, reference())
    position, rotation, velocity = anchor.update(reference())
    np.testing.assert_allclose(position, estimate["p"])
    np.testing.assert_allclose(rotation, R)
    np.testing.assert_allclose(velocity, [0, 0])
    q = Rotation.from_euler("z", 2, degrees=True).as_quat()[[3, 0, 1, 2]]
    next_ref = reference(1, [0.1, 0, 0], q)
    position, rotation, velocity = anchor.update(next_ref)
    np.testing.assert_allclose(position, estimate["p"] + R @ np.array([0.1, 0, 0]))
    np.testing.assert_allclose(velocity, (R @ np.array([3.0, 0, 0]))[:2])
    np.testing.assert_allclose(anchor.update(next_ref)[2], velocity)
    assert np.isclose(np.arctan2(rotation[1, 0], rotation[0, 0]), np.deg2rad(-179))
    with pytest.raises(ValueError):
        anchor.update({**next_ref, "session_id": 10})


@ASSETS
def test_root_head_whole_chunks_reset_and_worker_consumes_only_new_u():
    from robojudo.video.vision_worker import Sample, VisionWorker

    head = load_root_head("cpu")
    assert {p.dtype for p in head.parameters()} == {torch.float32}
    torch.manual_seed(42)
    u = torch.randn(1, 64, 1024)
    dt = torch.full((1, 64), 1 / 30)
    dt[:, 0] = 0
    with torch.inference_mode():
        whole = head(u, dt=dt)
        a = head(u[:, :50], dt=dt[:, :50])
        b = head(u[:, 50:], dt=dt[:, 50:], state=a["state"])
    for key in ("z", "root_position", "root_quaternion_wxyz"):
        torch.testing.assert_close(torch.cat((a[key], b[key]), 1), whole[key], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(whole["z"].norm(dim=-1).numpy(), 16, atol=1e-4)
    quat = whole["root_quaternion_wxyz"][0].numpy()
    assert np.all(np.sum(quat[:-1] * quat[1:], axis=1) > 0)
    w = VisionWorker.__new__(VisionWorker)
    w.device = "cpu"
    w.head = head
    w.result_count = 0
    w.reset_stream()
    w.samples.append(Sample(49, 49, 49 / 30, 100.0, None))
    w._root_results(u[0, :50], 50)
    w.samples.append(Sample(63, 63, 63 / 30, 101.0, None))
    w._root_results(u[0, 14:], 14)
    np.testing.assert_allclose(w.last_root_reference[1], whole["root_position"][0, -1].numpy(), atol=1e-5)
    assert w.root_head_state["history"].shape[1] == 14
    w.reset_stream()
    assert w.root_head_state is None and w.last_root_reference is None
    with torch.inference_mode():
        again = head(u, dt=dt)
    torch.testing.assert_close(again["z"], whole["z"])


@ASSETS
def test_481_observation_and_actor_parity_with_supplied_task_player():
    runtime, deployment, _ = estimator_modules()
    player_cls = importlib.import_module(runtime.__package__ + ".policy_runtime").ProprioPolicy
    player = player_cls.from_task_name(V7_DIR, "walk2_subject4")
    policy = UfoV7Policy(ConfigManager("g1_ufo_video_camera_v7").get_cfg().policy)
    engine = SensorEngine()
    last = policy.default_pos.copy()
    for i in range(241):
        q = policy.default_pos.copy()
        dq = np.zeros(29)
        g = np.zeros(3)
        f = np.array([0.0, 0, 9.81])
        if i > 160:
            t = (i - 160) * 0.005
            q += np.sin(t) * 0.01
            dq[:] = np.cos(t) * 0.01
            g[:] = [0.01, 0.02, 0.04]
            f[:] = [0.1, -0.05, 9.81]
        # Match successful actual target, including a synthetic guard limit.
        applied = np.clip((last - policy.default_pos) / (5 * policy.target_scale), -1, 1)
        action = player.sample(i * 0.005, g, f, q, dq, applied_action=applied)
        estimate = engine.step(SensorSample(i * 0.005, 100 + i * 0.005, q, dq, g, f))
        if action is None:
            continue
        policy.update_sensor(estimate)
        frame = player.task_frame
        command = player.task["command"][frame].numpy()
        yaw = command[3]
        rotation = Rotation.from_euler("z", yaw).as_matrix()
        # Set the same fixed-world command without task-player auto-enabling live control.
        source = reference(frame, command[:3], Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]])
        policy.alignment = SimpleNamespace(
            update=lambda _, command=command, rotation=rotation, frame=frame: (
                command[:3].copy(),
                rotation,
                player.task["velocity"][frame].numpy(),
            )
        )
        source["z"] = player.task["z"][frame].numpy()
        ours, _ = policy.get_observation(None, {"LatentCtrl": source})
        expected = deployment.pack_actor_observation(player.last_observation)[0].numpy()
        np.testing.assert_allclose(ours, expected, atol=3e-6, rtol=1e-5)
        offsets = policy.get_action(ours)
        target = player.commanded_targets(action)[0].numpy()
        np.testing.assert_allclose(offsets + policy.default_pos, target, atol=3e-6, rtol=1e-5)
        last = policy.default_pos + np.clip(offsets, -0.03, 0.03)
        policy.record_applied(last)
        np.testing.assert_allclose(policy.last_action, (last - policy.default_pos) / policy.target_scale, atol=1e-6)
        # The task player's history is overwritten with the actual command on its next tick.
    assert estimate["ready"] and estimate["count"] >= 100
    engine.reset()
    assert not bool(engine.frontend.ready[0]) and int(engine.frontend.count[0]) == 0


def test_lossless_reader_crc_and_old_tick_latch_without_publisher(monkeypatch):
    from test_g1_workstation_dds import Subscriber, state
    from unitree_sdk2py.core import channel

    from robojudo.environment.utils.g1_dds import G1StateReader

    monkeypatch.setattr(channel, "ChannelFactoryInitialize", lambda *a: None)
    monkeypatch.setattr(channel, "ChannelSubscriber", Subscriber)
    monkeypatch.setattr(channel, "ChannelPublisher", lambda *a: pytest.fail("Read-only reader created a publisher"))
    for error in ("crc", "tick"):
        reader = G1StateReader("lo", preserve_sensors=True)
        message = state(3 if error == "crc" else 2)
        if error == "crc":
            message.crc ^= 1
        reader._receive(message)
        assert reader.sensor_stream_fault
        previous = reader.latest()
        assert previous.tick == 2
        reader._receive(state(4))
        assert reader.latest().tick == 4 and reader.sensor_stream_fault
        reader.close()


@ASSETS
def test_readiness_rejects_synthetic_or_wrong_interface(tmp_path):
    import json

    from robojudo.pipeline.ufo_v7_pipeline import check_real_gate
    from robojudo.video.model_assets import verify_v7

    cfg = ConfigManager("g1_ufo_video_real_workstation_v7").get_cfg()
    cfg.env.unitree.net_if = "enp8s0"
    cfg.real_readiness_file = str(tmp_path / "gate.json")
    m = verify_v7()
    gate = dict(
        passed=True,
        mode="synthetic",
        hardware=None,
        net_if="enp8s0",
        checked_at=time.time(),
        actor_sha256=m["actor_sha256"],
        contact_sha256=m["contact_sha256"],
    )
    Path(cfg.real_readiness_file).write_text(json.dumps(gate))
    with pytest.raises(ValueError):
        check_real_gate(cfg)
    gate.update(mode="read-only", hardware={"native_hz": 500}, net_if="wlan0")
    Path(cfg.real_readiness_file).write_text(json.dumps(gate))
    with pytest.raises(ValueError):
        check_real_gate(cfg)


def test_estimator_backpressure_and_age_checks():
    estimator = EstimatorProcess.__new__(EstimatorProcess)
    estimator.check = lambda: None
    estimator.raw = queue.Queue(1)
    estimator.raw.put(sample(0))
    estimator.fault = threading.Event()
    with pytest.raises(EstimatorFault, match="overflow"):
        estimator.submit(sample(0.005))
    assert estimator.fault.is_set()

    class Shared:
        values = np.zeros(SNAPSHOT_SIZE)
        values[3] = 10.0
        values[9] = 1

        def get_lock(self):
            return threading.Lock()

        def __getitem__(self, key):
            return self.values[key]

    estimator.shared = Shared()
    assert estimator.latest(clock=lambda: 10.01, require_fresh=True)["age_s"] == pytest.approx(0.01)
    with pytest.raises(EstimatorFault, match="stale"):
        estimator.latest(clock=lambda: 10.0201, require_fresh=True)
