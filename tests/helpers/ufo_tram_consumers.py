"""Replay recorded TRAM commands through real M0/V8 Unix socket consumers in headless MuJoCo."""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from robojudo.config.config_manager import ConfigManager  # noqa: E402
from robojudo.pipeline.ufo_amo_pipeline import AXES  # noqa: E402
from robojudo.pipeline.ufo_m0_pipeline import UfoM0Pipeline  # noqa: E402
from robojudo.pipeline.ufo_v8_pipeline import UfoV8Pipeline  # noqa: E402
from robojudo.video.latent_packet import encode_packet  # noqa: E402
from robojudo.video.tram_assets import resolve_tram_b_model, verify_tram  # noqa: E402
from robojudo.video.tram_causal_b import CausalEncoder  # noqa: E402


def load_recording(directory):
    directory = Path(directory)
    with (directory / "latent_metadata.json").open() as source:
        metadata = json.load(source)
    if metadata.get("variant") != "tram" or metadata.get("lookahead_frames") != 0:
        raise ValueError("Expected a no-lookahead TRAM worker recording")
    return tuple(
        np.load(directory / (name + ".npy"), allow_pickle=False) for name in ("z", "pose36", "timestamps", "frame_id")
    )


def standing_commands(seconds):
    """Generate a standing reference using the actual deployed causal TRAM B bridge."""
    tram = verify_tram()
    sys.path.insert(0, str(tram))
    from bridge import G1CommandStream

    native = G1CommandStream(tram / "control", b_model=resolve_tram_b_model())
    encoder = CausalEncoder(native)
    frames = np.arange(int(np.ceil(seconds * 30)) + 2)
    times = frames / 30
    # Test V8's camera heading path with a small yaw change through the same packet.
    yaw = 0.10 * np.sin(0.8 * times)
    poses = np.tile(np.r_[0.0, 0.0, 0.79, 0.0, 0.0, 0.0, 1.0, native.default], (len(frames), 1))
    poses[:, 5], poses[:, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
    commands = [encoder.push(pose, t) for pose, t in zip(poses, times, strict=True)]
    return np.stack([command.z for command in commands]), poses, times, frames


def run(policy, seconds, recording=None):
    torch.set_num_threads(1)
    z, poses, times, indices = load_recording(recording) if recording else standing_commands(seconds)
    n = len(z)
    if (
        n < 2
        or z.shape != (n, 256)
        or poses.shape != (n, 36)
        or times.shape != (n,)
        or indices.shape != (n,)
        or not np.isfinite(z).all()
        or not np.isfinite(poses).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(indices) <= 0)
        or not np.allclose(np.linalg.norm(z, axis=1), 16, atol=1e-3)
        or not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, atol=1e-3)
    ):
        raise ValueError("Invalid ordered TRAM command recording")
    times = times - times[0]
    if times[-1] + 1 / 30 < seconds:
        raise ValueError(f"Recording only covers {times[-1]:.3f}s; lower --tracking-seconds")

    cfg = ConfigManager("g1_ufo_video_camera_v8" if policy == "v8" else "g1_ufo_video_camera").get_cfg()
    assert cfg.env.is_sim
    cfg.env.render = False
    cfg.ctrl = [next(ctrl for ctrl in cfg.ctrl if ctrl.ctrl_type == "LatentCtrl")]
    cfg.ctrl[0].variant = "tram"
    cfg.ctrl[0].socket_path = str(ROOT / f".local/ufo_tram/replay-{os.getpid()}.sock")
    pipeline = UfoV8Pipeline(cfg) if policy == "v8" else UfoM0Pipeline(cfg)
    protocol = "RZ03" if policy == "v8" else "RZ02"
    report = dict(
        passed=False,
        simulator="MuJoCo",
        policy=policy,
        variant="tram",
        protocol=protocol,
        robot_connected=False,
        camera_used=False,
        reference=str(Path(recording).resolve()) if recording else "standing-causal-B-fixture",
        tracking_requested_s=seconds,
    )
    durations, heights, tilts = [], [], []
    buttons = {}
    seq, read_index = 0, 0
    origin = time.monotonic()
    motion_start = None
    lost_at = None
    last_prime = -float("inf")

    def controls(_ctrl_data):
        return {name: name in buttons for name in pipeline.BUTTONS}, dict.fromkeys(AXES, 0.0)

    def send(sender, index, *, lost=False):
        nonlocal seq
        now = time.monotonic()
        root = {}
        if policy == "v8" and not lost:
            root = dict(root_position=poses[index, :3], root_quaternion=poses[index, [6, 3, 4, 5]])
        datagram = encode_packet(
            "tram",
            seq,
            now,
            np.zeros(256, dtype=np.float32) if lost else z[index],
            sample_time=now - origin,
            session_id=1,
            source_frame_id=int(indices[index]),
            produced_time=now,
            person_lost=lost,
            **root,
        )
        sender.sendto(datagram, cfg.ctrl[0].socket_path)
        seq += 1

    def cycle(sender, key=None, *, lost=False):
        nonlocal buttons, read_index, last_prime, lost_at
        buttons = {key} if key is not None else set()
        began = time.monotonic()
        if lost and lost_at is None:
            send(sender, max(0, read_index - 1), lost=True)
            lost_at = began
        elif not lost and motion_start is None and began - last_prime >= 1 / 30:
            # Supply an initial valid reference while V8 still stands and calibrates.
            send(sender, 0)
            last_prime = began
        elif not lost and motion_start is not None:
            while read_index < n and times[read_index] <= began - motion_start:
                send(sender, read_index)
                read_index += 1
        pipeline.step()
        durations.append(time.monotonic() - began)
        qpos = pipeline.env.data.qpos
        heights.append(float(qpos[2]))
        tilts.append(float(np.arccos(np.clip(1 - 2 * np.sum(qpos[4:6] ** 2), -1, 1))))
        if getattr(pipeline, "_fault_stop", False):
            raise RuntimeError(f"Control fault: {pipeline.stop_reason}")
        if heights[-1] < 0.45 and tilts[-1] > 1.0:
            raise RuntimeError(f"Simulated fall: height={heights[-1]:.3f}m, tilt={tilts[-1]:.3f}rad")
        time.sleep(max(0.0, pipeline.dt - (time.monotonic() - began)))

    def wait_state(sender, state, *, lost=False):
        until = time.monotonic() + 12
        while pipeline.real_state != state:
            if time.monotonic() > until:
                raise RuntimeError(f"Expected {state}, got {pipeline.real_state}")
            cycle(sender, lost=lost)

    try:
        # Leave the real CtrlManager and LatentCtrl transport in place; inject only button presses.
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
            patch.object(pipeline, "_controls", controls, create=True),
        ):
            if policy == "v8":
                cycle(sender)
                assert not pipeline._has_actuated
                cycle(sender, "A")
                wait_state(sender, "PREPARED")
                cycle(sender, "Y")
                wait_state(sender, "AMO")
                until = time.monotonic() + 1.5
                while time.monotonic() < until:
                    cycle(sender)
                cycle(sender, "B")
                wait_state(sender, "TRACKING")
            motion_start = time.monotonic()
            warmup_records = len(pipeline.video_metrics)
            while time.monotonic() - motion_start < seconds:
                cycle(sender)
                if policy == "v8" and pipeline.real_state != "TRACKING":
                    raise RuntimeError(f"Tracking interrupted: {pipeline.real_state}")
            assert len(pipeline.video_metrics) > warmup_records, "No recorded commands reached the Actor"
            cycle(sender, lost=True)
            if policy == "v8":
                wait_state(sender, "AMO", lost=True)
                cycle(sender, "R2", lost=True)
                assert pipeline.real_state == "STOPPED"
            else:
                assert pipeline._video_sim_return_reason == "person_lost"
            report["passed"] = True
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        report["error"] = str(exc)
    finally:
        samples = list(pipeline.video_metrics)
        sent_frames = {row["source_frame_id"] for row in samples}
        report.update(
            consumed_policy_steps=len(samples),
            consumed_distinct_source_frames=len(sent_frames),
            recorded_frames_dispatched=read_index,
            consumed_yaw_frames=sum("command_yaw_rad" in row for row in samples),
            min_base_height_m=min(heights, default=None),
            max_base_tilt_rad=max(tilts, default=None),
            control_compute_p95_s=float(np.percentile(durations, 95)) if durations else None,
            stop_reason=getattr(pipeline, "stop_reason", None),
            events=list(getattr(pipeline, "events", ())),
        )
        try:
            pipeline.safe_stop()
        finally:
            pipeline.ctrl_manager.shutdown()
            pipeline.env.shutdown()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy-version", choices=("m0", "v8"), required=True)
    parser.add_argument("--tracking-seconds", type=float, default=1.0)
    input_args = parser.add_mutually_exclusive_group(required=True)
    input_args.add_argument("--reference-dir", type=Path, help="TRAM worker --output-dir")
    input_args.add_argument("--standing-fixture", action="store_true", help="Encode a synthetic standing trajectory")
    args = parser.parse_args()
    if not np.isfinite(args.tracking_seconds) or not 0.02 <= args.tracking_seconds <= 30:
        parser.error("--tracking-seconds must be in [0.02, 30]")
    result = run(args.policy_version, args.tracking_seconds, args.reference_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "events"}), flush=True)
    raise SystemExit(0 if result["passed"] else 1)
