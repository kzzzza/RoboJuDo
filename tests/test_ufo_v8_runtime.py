"""Real TCN-GRU -> atomic local transport -> V8 inference, without camera/DDS."""

import json
import os
import socket
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from robojudo.config.config_manager import ConfigManager
from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
from robojudo.controller.latent_ctrl import LatentCtrl
from robojudo.pipeline.ufo_v8_pipeline import check_real_gate
from robojudo.policy.ufo_v8_policy import UfoV8Policy, heading
from robojudo.video.latent_packet import ROOT_PACKET_BYTES, decode_packet, encode_packet
from robojudo.video.model_assets import TCN_GRU_DIR, load_root_head
from robojudo.video.v8_assets import V8_DIR, policy_identity

torch.set_num_threads(1)
V8_ASSETS = pytest.mark.skipif(not (V8_DIR / "models/C64.pt").exists(), reason="Install verified V8 assets")
ROOT_ASSETS = pytest.mark.skipif(not (TCN_GRU_DIR / "best.pt").exists(), reason="Install verified TCN-GRU assets")


def policy_config(worker=None, version="v8"):
    from robojudo.deploy.models import CONTROL_MODELS
    cfg = ConfigManager("g1_ufo_video_camera" + CONTROL_MODELS[version].config_suffix).get_cfg().policy.model_copy(deep=True)
    cfg.actor_worker_cpu = worker
    return cfg


def measured_sensor(policy, phase=0.0):
    return dict(
        ready=True,
        R=Rotation.from_euler("xyz", [0.13, -0.09, 0.4 + phase]).as_matrix().astype(np.float32),
        q=(policy.default_pos + 0.01 * np.sin(np.arange(29) + phase)).astype(np.float32),
        dq=(0.05 * np.cos(np.arange(29) + phase)).astype(np.float32),
        omega=np.array([0.11, -0.07, 0.13], dtype=np.float32),
    )


@pytest.fixture
def short_socket_path():
    # AF_UNIX has a 108-byte address limit, unlike pytest's descriptive paths.
    with tempfile.TemporaryDirectory(prefix="sock-", dir=V8_DIR) as directory:
        yield str(Path(directory) / "v8.sock")


@V8_ASSETS
@ROOT_ASSETS
@pytest.mark.parametrize("version", ["v8", "c-full4"])
def test_real_root_head_chunks_reach_v8_as_atomic_same_frame_z_and_yaw(short_socket_path, version):
    """Consume only new logical u and carry RootHead state across chunks."""
    head = load_root_head("cpu")
    from robojudo.policy import policy_registry
    cfg = policy_config(version=version)
    policy = policy_registry.get(cfg.policy_type)(cfg)
    generator = torch.Generator().manual_seed(814)
    logical_u = torch.randn(1, 64, 1024, generator=generator)
    dt = torch.full((1, 64), 1 / 30)
    dt[:, 0] = 0
    with torch.inference_mode():
        whole = head(logical_u, dt=dt)
        first = head(logical_u[:, :50], dt=dt[:, :50])
        second = head(logical_u[:, 50:57], dt=dt[:, 50:57], state=first["state"])
        third = head(logical_u[:, 57:], dt=dt[:, 57:], state=second["state"])
    chunks = (first, second, third)
    for key in ("z", "root_position", "root_quaternion_wxyz"):
        torch.testing.assert_close(torch.cat([chunk[key] for chunk in chunks], 1), whole[key], atol=1e-5, rtol=1e-5)
    assert third["state"]["history"].shape[1] == 14
    path = short_socket_path
    controller = LatentCtrl(
        LatentCtrlCfg(source="socket", variant="tcn-gru", socket_path=path, stale_seconds=0.2, max_age_seconds=0.2)
    )
    expected_yaw = 0.0
    previous_yaw = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            for sequence, (source_frame, chunk) in enumerate(zip((49, 56, 63), chunks, strict=True)):
                z = chunk["z"][0, -1].numpy()
                position = chunk["root_position"][0, -1].numpy()
                quaternion = chunk["root_quaternion_wxyz"][0, -1].numpy()
                capture_time = time.monotonic()
                packet = encode_packet(
                    "tcn-gru",
                    sequence,
                    capture_time,
                    z,
                    session_id=817,
                    source_frame_id=source_frame,
                    sample_time=source_frame / 30,
                    produced_time=capture_time,
                    root_position=position,
                    root_quaternion=quaternion,
                )
                assert packet[:4] == b"RZ03" and len(packet) == ROOT_PACKET_BYTES
                decoded = decode_packet(packet)
                sender.sendto(packet, path)
                source = controller.get_data()
                assert source["valid"] and not source["person_lost"]
                assert source["session_id"] == 817 and source["frame_id"] == sequence
                assert source["source_frame_id"] == source_frame
                assert source["sample_time"] == source_frame / 30
                assert source["capture_time"] == capture_time
                np.testing.assert_array_equal(source["z"], decoded.z)
                np.testing.assert_array_equal(source["root_position"], decoded.root_position)
                np.testing.assert_array_equal(source["root_quaternion"], decoded.root_quaternion)
                np.testing.assert_allclose(np.linalg.norm(source["z"]), 16, atol=1e-4)
                sensor = measured_sensor(policy, phase=sequence * 0.01)
                policy.update_sensor(sensor)
                yaw = heading(quaternion)
                if previous_yaw is None:
                    policy.anchor(sensor, source)
                else:
                    expected_yaw += np.arctan2(np.sin(yaw - previous_yaw), np.cos(yaw - previous_yaw))
                previous_yaw = yaw
                observation, extras = policy.get_observation(None, {"LatentCtrl": source})
                np.testing.assert_array_equal(observation[-256:], source["z"])
                assert extras["command_yaw_rad"] == pytest.approx(expected_yaw, abs=1e-10)
                actual_before = policy.last_action.copy()
                offsets = policy.get_action(observation)
                assert offsets.shape == (29,) and np.isfinite(offsets).all()
                np.testing.assert_array_equal(policy.last_action, actual_before)
                policy.record_applied(policy.default_pos + offsets)
                # A repeated transport read is not a new root/yaw observation.
                repeated = controller.get_data()
                assert repeated["frame_id"] == sequence
                policy.get_observation(None, {"LatentCtrl": repeated})
                assert policy.command_yaw == pytest.approx(expected_yaw, abs=1e-10)

            # Restarted video is a new calibration session, not a continuation.
            sender.sendto(
                encode_packet(
                    "tcn-gru",
                    0,
                    time.monotonic(),
                    z,
                    session_id=818,
                    source_frame_id=0,
                    sample_time=0,
                    root_position=position,
                    root_quaternion=quaternion,
                ),
                path,
            )
            restarted = controller.get_data()
            assert restarted["valid"] and restarted["session_id"] == 818
            with pytest.raises(ValueError, match="session changed"):
                policy.get_observation(None, {"LatentCtrl": restarted})
            # Person loss clears z and root together before any later recovery.
            sender.sendto(
                encode_packet(
                    "tcn-gru", 1, time.monotonic(), np.zeros(256, np.float32), session_id=818, person_lost=True
                ),
                path,
            )
            lost = controller.get_data()
            assert lost["person_lost"] and not lost["valid"]
            assert lost["z"] is None and lost["root_quaternion"] is None and lost["root_position"] is None
    finally:
        controller.shutdown()
    assert not Path(path).exists()


@pytest.fixture
def real_gate(tmp_path, monkeypatch):
    if not (V8_DIR / "models/C64.pt").exists():
        pytest.skip("Install verified V8 assets")
    # The readiness check must remain a pure file/identity check. Fail before
    # reader or environment creation can reach any real DDS SDK publisher.
    from robojudo.environment.unitree_g1_dds_env import UnitreeG1DdsEnv
    from robojudo.environment.utils.g1_dds import G1StateReader

    def forbidden(*args, **kwargs):
        pytest.fail("Readiness gate attempted to initialize robot DDS")

    monkeypatch.setattr(UnitreeG1DdsEnv, "__init__", forbidden)
    monkeypatch.setattr(G1StateReader, "__init__", forbidden)
    cfg = ConfigManager("g1_ufo_video_real_workstation_v8").get_cfg()
    cfg.env.unitree.net_if = "enp8s0"
    cfg.real_readiness_file = str(tmp_path / "readiness.json")
    gate = dict(
        passed=True,
        mode="read-only",
        hardware={"native_hz": 500, "samples": 2000},
        protocol="ufo_v8_heading_v1",
        net_if="enp8s0",
        policy_identity=policy_identity(cfg.policy.model_dir, cfg.policy.policy_path),
        checked_at=time.time(),
    )
    return cfg, gate


def write_gate(cfg, gate):
    Path(cfg.real_readiness_file).write_text(json.dumps(gate))


def test_v8_read_only_gate_accepts_matching_fresh_policy_without_dds(real_gate):
    cfg, gate = real_gate
    write_gate(cfg, gate)
    assert check_real_gate(cfg) == "tick"


def test_v8_source_clock_requires_verified_bootstrap(real_gate):
    cfg, gate = real_gate
    gate["hardware"].update(sensor_clock="dds-source", continuous_samples=True)
    write_gate(cfg, gate)
    with pytest.raises(ValueError, match="verified sensor clock"):
        check_real_gate(cfg)
    gate["hardware"]["source_clock_verified"] = True
    write_gate(cfg, gate)
    assert check_real_gate(cfg) == "dds-source"


@pytest.mark.parametrize(
    "case", ["v7", "not-read-only", "wrong-policy", "wrong-interface", "expired", "future", "failed", "no-hardware"]
)
def test_v8_read_only_gate_rejects_incompatible_or_stale_results(real_gate, case):
    cfg, gate = real_gate
    if case == "v7":
        gate["protocol"] = "ufo_v7_proprio_v1"
    elif case == "not-read-only":
        gate["mode"] = "synthetic"
    elif case == "wrong-policy":
        gate["policy_identity"]["policy_sha256"] = "0" * 64
    elif case == "wrong-interface":
        gate["net_if"] = "wlan0"
    elif case == "expired":
        gate["checked_at"] = time.time() - 3601
    elif case == "future":
        gate["checked_at"] = time.time() + 30
    elif case == "failed":
        gate["passed"] = False
    else:
        gate["hardware"] = None
    write_gate(cfg, gate)
    with pytest.raises(ValueError, match="read-only readiness gate"):
        check_real_gate(cfg)


@V8_ASSETS
def test_two_thread_actor_on_available_cpu8_matches_single_thread_numerically():
    if not hasattr(os, "sched_getaffinity") or 8 not in os.sched_getaffinity(0):
        pytest.skip("CPU 8 is not available for the V8 Actor worker")
    single = UfoV8Policy(policy_config())
    parallel = UfoV8Policy(policy_config(worker=8))
    assert single.actor_threads == 1 and parallel.actor_threads == 2
    assert parallel.actor.get_session_options().intra_op_num_threads == 2
    assert parallel.actor.get_session_options().get_session_config_entry("session.intra_op_thread_affinities") == "9"
    generator = np.random.default_rng(272)
    for index in range(6):
        z = generator.normal(size=256).astype(np.float32)
        z *= 16 / np.linalg.norm(z)
        quaternion = Rotation.from_euler("z", 0.12 * index).as_quat()[[3, 0, 1, 2]]
        source = dict(session_id=8, frame_id=index, sample_time=index / 30, z=z, root_quaternion=quaternion)
        observation = None
        for policy in (single, parallel):
            sensor = measured_sensor(policy, index * 0.03)
            policy.update_sensor(sensor)
            if index == 0:
                policy.anchor(sensor, source)
            current, _ = policy.get_observation(None, {"LatentCtrl": source})
            if observation is None:
                observation = current
            else:
                np.testing.assert_array_equal(current, observation)
        single_offsets = single.get_action(observation)
        parallel_offsets = parallel.get_action(observation)
        np.testing.assert_allclose(parallel.last_base, single.last_base, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(parallel.last_residual, single.last_residual, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(parallel_offsets, single_offsets, atol=2e-6, rtol=2e-5)
        # Both histories receive the same successfully executed guarded target.
        target = single.default_pos + single_offsets * 0.4
        single.record_applied(target)
        parallel.record_applied(target)
