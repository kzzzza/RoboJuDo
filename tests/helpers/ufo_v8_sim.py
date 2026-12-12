"""Paced headless V8/AMO physics, using offline reference z and yaw (no camera)."""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from box import Box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import robojudo.pipeline.ufo_amo_pipeline as base  # noqa: E402
from robojudo.config.config_manager import ConfigManager  # noqa: E402
from robojudo.pipeline.ufo_v8_pipeline import UfoV8Pipeline  # noqa: E402,F401
from robojudo.video.v8_assets import V8_DIR, verify_v8  # noqa: E402


def reference_z():
    """Reviewed package reference FK/B only; never simulator truth fed to Actor."""
    verify_v8()
    sys.path.insert(0, str(V8_DIR))
    from runtime import ReferenceFK, prepare_reference

    contract = json.loads((V8_DIR / "models/contract.json").read_text())
    q = np.array([contract["default_joint_angles"][n] for n in contract["joint_names"]])
    pose = np.r_[0.0, 0.0, 0.79, 0.0, 0.0, 0.0, 1.0, q]
    z, _ = prepare_reference(ReferenceFK(), np.tile(pose, (12, 1)))
    return z[0].copy()


def run(output, policy_path=None, seconds=1.0, turn=False, policy_version="v8", manual_yaw=False):
    torch.set_num_threads(1)
    z = reference_z()
    from robojudo.deploy.models import CONTROL_MODELS
    from robojudo.pipeline import pipeline_registry
    cfg = ConfigManager("g1_ufo_video_camera" + CONTROL_MODELS[policy_version].config_suffix).get_cfg()
    cfg.env.render = False
    if policy_path:
        cfg.policy.policy_path = policy_path

    class Controls:
        buttons = {}
        axes = dict.fromkeys(base.AXES, 0.0)
        valid = True
        phase = None
        session = 1
        controllers = {"LatentCtrl": SimpleNamespace(inst=SimpleNamespace(set_playing=lambda _: None))}

        def get_ctrl_data(self, data):
            now = time.monotonic()
            frame = int(now * 30)
            yaw = 0.0 if not turn or self.phase is None else 0.15 * np.sin((frame / 30 - self.phase) * 0.7)
            return Box(
                UnitreeCtrl=dict(buttons=self.buttons, axes=self.axes, button_event=[]),
                LatentCtrl=dict(
                    valid=self.valid,
                    person_lost=not self.valid,
                    ended=False,
                    z=z,
                    capture_time=now,
                    produced_time=now,
                    frame_id=frame,
                    session_id=self.session,
                    sample_time=frame / 30,
                    root_position=np.zeros(3),
                    root_quaternion=np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                ),
            )

        def post_step_callback(self, _):
            pass

        def shutdown(self):
            pass

    controls = Controls()
    with patch.object(base, "CtrlManager", return_value=controls):
        pipeline = pipeline_registry.get(cfg.pipeline_type)(cfg)
    durations = []
    heights = []
    maxages = []

    def cycle(keys=None):
        controls.buttons = keys or {}
        began = time.monotonic()
        pipeline.step()
        durations.append(time.monotonic() - began)
        heights.append(float(pipeline.env.data.qpos[2]))
        if pipeline._observing and pipeline._estimate is not None:
            maxages.append(pipeline._estimate["age_s"])
        assert not pipeline._fault_stop, pipeline.stop_reason
        time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

    def wait(state, timeout=12):
        until = time.monotonic() + timeout
        while pipeline.real_state != state:
            assert time.monotonic() < until, (state, pipeline.real_state, pipeline.stop_reason)
            cycle()

    try:
        cycle()
        assert not pipeline._has_actuated
        cycle({"A": True})
        wait("PREPARED")
        cycle({"Y": True})
        wait("AMO")
        for _ in range(75):
            cycle()
        cycle({"B": True})
        wait("TRACKING")
        if manual_yaw:
            cycle()  # Center the stick after TRACKING entry.
            controls.axes["RightX"] = 1.0
            for _ in range(5):
                cycle()
            assert pipeline.real_state == "TRACKING"
            assert np.isclose(pipeline.policy.policy.fix_yaw, np.deg2rad(5))
            assert np.isclose(pipeline.video_metrics[-1]["fix_yaw_rad"], np.deg2rad(5))
            controls.axes["RightX"] = 0.0
            cycle()
            controls.axes["RightX"] = -1.0
            cycle()
            assert pipeline.real_state == "TRACKING"
            assert np.isclose(pipeline.policy.policy.fix_yaw, 0.)
            controls.axes["RightX"] = 0.0
        controls.phase = time.monotonic()
        for _ in range(round(seconds / 0.02)):
            cycle()
        assert min(heights) > 0.55, min(heights)
        cycle({"Y": True})
        wait("AMO")
        cycle({"R2": True})
        cycle()
        assert pipeline.real_state == "STOPPED"
        cycle({"A": True})
        wait("PREPARED")
        cycle({"Y": True})
        wait("AMO")
        report = dict(
            passed=True,
            robot_connected=False,
            camera_used=False,
            reference="offline-static-B-and-heading",
            tracking_seconds=seconds,
            manual_yaw_test=manual_yaw,
            turn=turn,
            min_height_m=min(heights),
            control_compute_p99_s=float(np.percentile(durations, 99)),
            control_compute_max_s=max(durations),
            estimate_age_max_s=max(maxages),
            control=pipeline.metrics(),
            visual_commands=list(pipeline.video_metrics),
        )
    except Exception as exc:
        report = dict(
            passed=False, error=str(exc), robot_connected=False, camera_used=False, control=pipeline.metrics()
        )
        raise
    finally:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        if "report" in locals():
            Path(output).write_text(json.dumps(report, indent=2) + "\n")
        pipeline.safe_stop()
        pipeline.ctrl_manager.shutdown()
        pipeline.env.shutdown()
    print(json.dumps({k: v for k, v in report.items() if k not in ("control", "visual_commands")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--policy-path")
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--turn", action="store_true")
    parser.add_argument("--manual-yaw", action="store_true", help="Exercise 5-degree stick trim in simulation")
    parser.add_argument("--policy-version", choices=("v8", "c-full4"), default="v8")
    args = parser.parse_args()
    run(args.output, args.policy_path, args.seconds, args.turn, args.policy_version, args.manual_yaw)
