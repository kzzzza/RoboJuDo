"""Paced headless C_full4/AMO physics, using offline reference z and yaw (no camera)."""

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
from robojudo.pipeline.ufo_heading_pipeline import UfoHeadingPipeline  # noqa: E402,F401


def reference_z():
    """Static reference through the retained teacher StateAdapter/B, not simulator feedback."""
    from robojudo.video.vision_worker import _load_bundle
    bundle = _load_bundle(ROOT / ".local/rgb_bfm/original_pipeline")
    bundle.verify()
    from lib.util.ufo_bfm import BackwardEncoder, source_adapter
    adapter = source_adapter()
    angles = adapter.contract["default_joint_angles"]
    dof = np.array([angles[n] for n in adapter.model_joint_names], dtype=np.float32)
    raw = dict(fps=np.array([30]), root_trans=np.tile([0., 0., .79], (50, 1)),
               root_rot_quat=np.tile([1., 0., 0., 0.], (50, 1)), dof=np.tile(dof, (50, 1)))
    state, privileged = adapter.observations(raw, np.arange(50) / 30.)
    return BackwardEncoder().encode(state[-1:], privileged[-1:])[0].copy()


def run(output, policy_path=None, seconds=1.0, turn=False, policy_version="c-full4", manual_yaw=False,
        teacher_reference=None, reference_latency=0.0, reference_interval=1/30):
    torch.set_num_threads(1)
    reference = None
    if teacher_reference:
        with np.load(teacher_reference, allow_pickle=False) as data:
            reference = {key: data[key].copy() for key in ("z", "root_position", "root_quaternion")}
    z = reference["z"] if reference is not None else reference_z()
    from robojudo.deploy.models import CONTROL_MODELS
    from robojudo.pipeline import pipeline_registry
    cfg = ConfigManager("g1_ufo_video_camera" + (CONTROL_MODELS[policy_version].config_suffix or "_amo")).get_cfg()
    cfg.env.render = False
    if reference is not None:
        from robojudo.deploy.models import configure_policy_options
        configure_policy_options(cfg, SimpleNamespace(policy_path=None, latent_variant="teacher", sensor_clock=None))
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
            frame = int(now / reference_interval)
            capture_time = frame * reference_interval - reference_latency
            age = now - capture_time
            source_valid = self.valid and age <= cfg.ctrl[-1].max_age_seconds
            yaw = 0.0 if not turn or self.phase is None else 0.15 * np.sin((frame * reference_interval - self.phase) * 0.7)
            return Box(
                UnitreeCtrl=dict(buttons=self.buttons, axes=self.axes, button_event=[]),
                LatentCtrl=dict(
                    valid=source_valid,
                    age=age,
                    person_lost=not self.valid,
                    ended=False,
                    z=z,
                    capture_time=capture_time,
                    produced_time=frame * reference_interval,
                    frame_id=frame,
                    session_id=self.session,
                    sample_time=frame * reference_interval,
                    root_position=reference["root_position"] if reference is not None else np.zeros(3),
                    root_quaternion=reference["root_quaternion"] if reference is not None else
                                    np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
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
        if getattr(pipeline, "_observing", False) and pipeline._estimate is not None:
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
            reference="saved-teacher-RGB-reference" if reference is not None else "offline-static-B-and-heading",
            tracking_seconds=seconds,
            reference_latency_s=reference_latency,
            reference_interval_s=reference_interval,
            manual_yaw_test=manual_yaw,
            turn=turn,
            min_height_m=min(heights),
            control_compute_p99_s=float(np.percentile(durations, 99)),
            control_compute_max_s=max(durations),
            estimate_age_max_s=max(maxages) if maxages else None,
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
    parser.add_argument("--policy-version", choices=("m0", "c-full4"), default="c-full4")
    parser.add_argument("--teacher-reference", help="Saved teacher z/root NPZ; simulation only")
    parser.add_argument("--reference-latency", type=float, default=0.0)
    parser.add_argument("--reference-interval", type=float, default=1/30)
    args = parser.parse_args()
    run(args.output, args.policy_path, args.seconds, args.turn, args.policy_version, args.manual_yaw,
        args.teacher_reference, args.reference_latency, args.reference_interval)
