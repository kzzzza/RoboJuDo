"""Real TCN-GRU -> atomic local transport -> Heading inference, without camera/DDS."""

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
from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy
from robojudo.policy.ufo_heading_policy import heading
from robojudo.video.latent_packet import ROOT_PACKET_BYTES, decode_packet, encode_packet
from robojudo.video.model_assets import TCN_GRU_DIR, load_root_head
from robojudo.video.c_full4_assets import MODEL_DIR, DEFAULT_POLICY

torch.set_num_threads(1)
Heading_ASSETS = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="Install verified Heading assets")
ROOT_ASSETS = pytest.mark.skipif(not (TCN_GRU_DIR / "best.pt").exists(), reason="Install verified TCN-GRU assets")


def policy_config(worker=None, version="c-full4"):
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
    with tempfile.TemporaryDirectory(prefix="sock-", dir="/tmp") as directory:
        yield str(Path(directory) / "heading.sock")


@Heading_ASSETS
@ROOT_ASSETS
@pytest.mark.parametrize("version", ["c-full4"])
def test_real_root_head_chunks_reach_heading_as_atomic_same_frame_z_and_yaw(short_socket_path, version):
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


@Heading_ASSETS
def test_two_thread_actor_on_available_cpu8_matches_single_thread_numerically():
    if not hasattr(os, "sched_getaffinity") or 8 not in os.sched_getaffinity(0):
        pytest.skip("CPU 8 is not available for the Heading Actor worker")
    single = UfoCFull4Policy(policy_config())
    parallel = UfoCFull4Policy(policy_config(worker=8))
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
        np.testing.assert_allclose(parallel.last_raw_action, single.last_raw_action, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(parallel.last_corrected_z, single.last_corrected_z, atol=1e-7, rtol=1e-6)
        np.testing.assert_allclose(parallel_offsets, single_offsets, atol=2e-6, rtol=2e-5)
        # Both histories receive the same successfully executed guarded target.
        target = single.default_pos + single_offsets * 0.4
        single.record_applied(target)
        parallel.record_applied(target)
