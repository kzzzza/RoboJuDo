"""Actual C_full4 GLFW/KeyboardCtrl regression; no camera or robot DDS participant."""

import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from ufo_heading_sim import reference_z

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from robojudo.config.config_manager import ConfigManager  # noqa: E402
from robojudo.pipeline.ufo_c_full4_pipeline import UfoCFull4Pipeline  # noqa: E402
from robojudo.video.latent_packet import encode_packet  # noqa: E402
from robojudo.video.c_full4_assets import resolve_policy  # noqa: E402


def run(output, *, policy_path=None, idle_seconds=3.0, tracking_seconds=1.0):
    """Send offline standing z/yaw through the real socket and tap real key queues."""
    report = dict(passed=False, camera_used=False, robot_connected=False, reference="offline-static-B-and-heading")
    durations, heights, rows = [], [], []
    pipeline = sender = None
    endpoint = ROOT / f".local/gui-{os.getpid()}.sock"
    stage = "startup"
    try:
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("Actual GLFW GUI regression requires desktop DISPLAY")
        assert idle_seconds >= 3 and tracking_seconds >= 1
        torch.set_num_threads(1)
        z = reference_z()
        cfg = ConfigManager("g1_ufo_video_camera_c_full4").get_cfg()
        assert cfg.env.is_sim and cfg.env.env_type == "SensorMujocoEnv"
        assert cfg.env.render and cfg.pipeline_type == "UfoCFull4Pipeline"
        cfg.ctrl[-1].socket_path = str(endpoint)
        if policy_path is not None:
            cfg.policy.policy_path = str(resolve_policy(policy_path, cfg.policy.model_dir))
        pipeline = UfoCFull4Pipeline(cfg)
        viewer = pipeline.env.viewer
        assert viewer is not None and viewer.is_alive
        keyboard = pipeline.ctrl_manager.controllers["KeyboardCtrl"].inst
        sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        origin, last_frame = time.monotonic(), -1

        def cycle(key=None):
            nonlocal last_frame
            began = time.monotonic()
            frame = int((began - origin) * 30)
            if frame > last_frame:
                last_frame = frame
                sender.sendto(
                    encode_packet(
                        "tcn-gru", frame, began, z, session_id=73, sample_time=frame / 30,
                        root_position=np.zeros(3), root_quaternion=[1.0, 0.0, 0.0, 0.0],
                    ),
                    str(endpoint),
                )
            if key is not None:
                # Deliberately exercise a complete short tap within one control poll.
                for pressed in (True, False):
                    keyboard.event_queue.put(
                        dict(type="keyboard", name=key, pressed=pressed, timestamp=time.time())
                    )
            before = pipeline.counts["commands_sent"] + pipeline.counts["holds_sent"]
            try:
                pipeline.step()
            finally:
                duration = time.monotonic() - began
                durations.append(duration)
                height = float(pipeline.env.data.qpos[2])
                heights.append(height)
                row = dict(stage=stage, state=pipeline.real_state, compute_s=duration, height_m=height, key=key)
                if pipeline._estimate is not None:
                    row.update(
                        estimate_age_s=pipeline._estimate["age_s"],
                        estimator_samples=pipeline._estimate["samples"],
                        calibration_count=pipeline._estimate["count"],
                        calibration_epoch=pipeline._estimate["epoch"],
                    )
                rows.append(row)
            assert viewer.is_alive, "GLFW viewer closed during regression"
            assert not pipeline._fault_stop, pipeline.stop_reason
            after = pipeline.counts["commands_sent"] + pipeline.counts["holds_sent"]
            assert after - before in (0, 1), "Multiple target writes in one control cycle"
            assert height > 0.55, f"Low simulated base height: {height:.3f}m"
            time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

        def wait(state, timeout=12):
            deadline = time.monotonic() + timeout
            while pipeline.real_state != state:
                assert time.monotonic() < deadline, (state, pipeline.real_state, pipeline.stop_reason)
                cycle()

        def hold(seconds):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                cycle()

        stage = "disarmed_idle"
        hold(idle_seconds)
        assert pipeline.real_state == "DISARMED" and not pipeline._has_actuated
        assert pipeline.counts["commands_sent"] == pipeline.counts["holds_sent"] == 0
        assert viewer.control_status[0] == "DISARMED"
        stage = "A_pose"
        cycle("a")
        assert pipeline.real_state == "INITIALIZING"
        wait("PREPARED")
        stage = "Y_AMO"
        cycle("y")
        wait("AMO")
        hold(1.5)
        stage = "B_calibration"
        cycle("b")
        assert pipeline.real_state == "SETTLING"
        wait("TRACKING")
        assert pipeline._epoch == 1
        assert pipeline._estimate["ready"] and pipeline._estimate["count"] >= 200
        assert pipeline._estimate["epoch"] == pipeline._epoch
        stage = "tracking"
        hold(tracking_seconds)
        assert pipeline.counts["UFO_inferences"] > 0
        stage = "Y_return"
        cycle("y")
        wait("AMO")
        stage = "R2_stop"
        before = (pipeline.counts["AMO_inferences"], pipeline.counts["UFO_inferences"])
        cycle("Key.space")
        assert pipeline.real_state == "STOPPED"
        assert before == (pipeline.counts["AMO_inferences"], pipeline.counts["UFO_inferences"])
        cycle()  # Release must be observed before rearming.
        stage = "A_restart"
        cycle("a")
        assert pipeline.real_state == "INITIALIZING"
        wait("PREPARED")
        stage = "Y_restart"
        cycle("y")
        wait("AMO")
        hold(0.5)
        assert viewer.control_status[0] == "AMO"
        report.update(passed=True, idle_seconds=idle_seconds, tracking_seconds=tracking_seconds)
    except BaseException as exc:
        report.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        report.update(stage=stage, cycles=len(rows), last_cycles=rows[-20:])
        if durations:
            report.update(
                control_compute_p99_s=float(np.percentile(durations, 99)),
                control_compute_max_s=max(durations), min_height_m=min(heights),
            )
        if pipeline is not None:
            report["control"] = pipeline.metrics()
            report["visual_commands"] = list(pipeline.video_metrics)
            report["cycle_metrics"] = rows
            cleanup_errors = []
            for cleanup in (pipeline.safe_stop, pipeline.ctrl_manager.shutdown, pipeline.env.shutdown):
                try:
                    cleanup()
                except BaseException as exc:
                    cleanup_errors.append(f"{type(exc).__name__}: {exc}")
            if cleanup_errors:
                report.update(passed=False, cleanup_errors=cleanup_errors)
        if sender is not None:
            sender.close()
        endpoint.unlink(missing_ok=True)
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in (
        "control", "visual_commands", "cycle_metrics", "last_cycles", "traceback"
    )}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default=str(ROOT / ".local/gui-check.json"))
    parser.add_argument("--policy-path")
    parser.add_argument("--idle-seconds", type=float, default=3.0)
    parser.add_argument("--tracking-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.idle_seconds < 3 or args.tracking_seconds < 1:
        parser.error("--idle-seconds must be >=3 and --tracking-seconds must be >=1")
    result = run(
        args.output,
        policy_path=args.policy_path,
        idle_seconds=args.idle_seconds,
        tracking_seconds=args.tracking_seconds,
    )
    raise SystemExit(0 if result["passed"] else 1)
