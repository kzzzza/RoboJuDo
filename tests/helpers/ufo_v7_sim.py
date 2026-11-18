"""Paced real-model V7 MuJoCo regression, optionally consuming the full visual worker."""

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
from robojudo.controller.latent_ctrl import LatentCtrl  # noqa: E402
from robojudo.pipeline.ufo_v7_pipeline import UfoV7Pipeline  # noqa: E402
from robojudo.video.model_assets import V7_DIR  # noqa: E402


def run(output, socket_path=None, tracking_seconds=1, live=False):
    torch.set_num_threads(1)
    cfg = ConfigManager("g1_ufo_video_camera_v7").get_cfg()
    cfg.env.render = False
    task = torch.load(V7_DIR / "tasks/walk2_subject4.pt", weights_only=True)
    latent = None
    if socket_path:
        cfg.ctrl[-1].socket_path = socket_path
        latent = LatentCtrl(cfg.ctrl[-1])

    class Controls:
        buttons = {}
        valid = True
        frame = 0
        controllers = {"LatentCtrl": SimpleNamespace(inst=SimpleNamespace(set_playing=lambda _: None))}

        def get_ctrl_data(self, data):
            self.frame += 1
            source = (
                latent.get_data()
                if latent
                else dict(
                    valid=self.valid,
                    person_lost=not self.valid,
                    ended=False,
                    capture_time=time.monotonic(),
                    produced_time=time.monotonic(),
                    frame_id=self.frame,
                    session_id=1,
                    sample_time=self.frame / 50,
                    z=task["z"][0].numpy(),
                    root_position=np.zeros(3),
                    root_quaternion=np.array([1.0, 0, 0, 0]),
                )
            )
            if not self.valid:
                source["valid"] = False
            return Box(
                UnitreeCtrl=dict(buttons=self.buttons, axes=dict.fromkeys(base.AXES, 0.0), button_event=[]),
                LatentCtrl=source,
            )

        def post_step_callback(self, _):
            pass

        def shutdown(self):
            pass

    controls = Controls()
    with patch.object(base, "CtrlManager", return_value=controls):
        pipeline = UfoV7Pipeline(cfg)
    durations = []
    heights = []
    states = []
    maxages = []
    diagnostics = []

    def cycle(keys=None):
        controls.buttons = keys or {}
        began = time.monotonic()
        pipeline.step()
        durations.append(time.monotonic() - began)
        heights.append(float(pipeline.env.data.qpos[2]))
        states.append(pipeline.real_state)
        if pipeline._observing:
            maxages.append(pipeline._estimate["age_s"])
        if pipeline._estimate is not None:
            diagnostics.append(
                dict(
                    state=pipeline.real_state,
                    truth_position=pipeline.env.data.qpos[:3].tolist(),
                    truth_quat=pipeline.env.data.qpos[3:7].tolist(),
                    estimate_position=pipeline._estimate["p"].tolist(),
                    estimate_R=pipeline._estimate["R"].tolist(),
                    confidence=pipeline._estimate["rho"],
                    ready=pipeline._estimate["ready"],
                    q=pipeline.env.dof_pos.tolist(),
                    target=pipeline._last_q.tolist(),
                )
            )
        if pipeline._fault_stop:
            raise AssertionError(pipeline.stop_reason)
        time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

    def wait(state, timeout=12):
        until = time.monotonic() + timeout
        while pipeline.real_state != state:
            if time.monotonic() > until:
                details = pipeline.metrics()
                details.pop("samples", None)
                raise AssertionError(f"Waiting for {state}, got {pipeline.real_state}, {details}")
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
        if latent:
            until = time.monotonic() + 45
            while not pipeline._valid_source(latent.get_data()):
                if time.monotonic() > until:
                    raise AssertionError("No fresh full-visual reference")
                cycle()
        cycle({"B": True})
        wait("TRACKING")
        for _ in range(round(tracking_seconds / 0.02)):
            cycle()
        assert min(heights) > 0.55, min(heights)
        controls.valid = False
        cycle()
        wait("AMO")
        controls.valid = True
        cycle({"R2": True})
        cycle()
        assert pipeline.real_state == "STOPPED"
        cycle({"A": True})
        wait("PREPARED")
        cycle({"Y": True})
        wait("AMO")
        if latent and not live:
            until = time.monotonic() + 45
            while not latent.get_data()["ended"]:
                if time.monotonic() > until:
                    raise AssertionError("Visual source did not finish")
                cycle()
        report = dict(
            passed=True,
            robot_connected=False,
            source="visual" if latent else "packaged-standing-z",
            tracking_seconds=tracking_seconds,
            min_height_m=min(heights),
            control_compute_p99_s=float(np.percentile(durations, 99)),
            control_compute_max_s=max(durations),
            estimate_age_max_s=max(maxages),
            steps=len(states),
            states=sorted(set(states)),
            v7=pipeline.metrics(),
            visual_commands=list(pipeline.video_metrics),
        )
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("v7", "visual_commands")}), flush=True)
    except Exception as exc:
        Path(output).write_text(
            json.dumps(
                dict(
                    passed=False,
                    robot_connected=False,
                    error=str(exc),
                    tracking_seconds=tracking_seconds,
                    v7=pipeline.metrics(),
                ),
                indent=2,
            )
            + "\n"
        )
        raise
    finally:
        Path(output).with_suffix(".diagnostics.json").write_text(json.dumps(diagnostics) + "\n")
        pipeline.safe_stop()
        pipeline.env.shutdown()
        if latent:
            latent.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--socket")
    parser.add_argument("--tracking-seconds", type=float, default=1.0)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.output, args.socket, args.tracking_seconds, args.live)
