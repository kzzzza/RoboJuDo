"""Replay captured TRAM z/root in isolated headless MuJoCo, with optional frozen reference."""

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
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", choices=["m0", "c-full4"], required=True)
    parser.add_argument("--mode", choices=["live", "frozen"], default="live")
    parser.add_argument("--start", type=float, default=8)
    parser.add_argument("--seconds", type=float, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    capture = Path(args.capture)
    trace = np.load(capture / "trace.npz", allow_pickle=False)
    meta = json.loads((capture / "capture.json").read_text())
    relative = trace["finished_at"] - meta["first_valid"]
    first = int(np.searchsorted(relative, args.start))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    import robojudo.pipeline.ufo_amo_pipeline as base
    from robojudo.config.config_manager import ConfigManager
    from robojudo.pipeline import pipeline_registry

    suffix = "_c_full4" if args.model == "c-full4" else "_amo"
    cfg = ConfigManager("g1_ufo_video_camera" + suffix).get_cfg()
    assert cfg.env.is_sim
    cfg.env.render = False
    state = {"buttons": {}, "start": None, "idx": first}

    class Controls:
        controllers = {"LatentCtrl": SimpleNamespace(inst=SimpleNamespace(set_playing=lambda _: None))}

        def get_ctrl_data(self, data):
            now = time.monotonic()
            elapsed = 0 if state["start"] is None else now - state["start"]
            idx = (
                first
                if args.mode == "frozen"
                else max(
                    first,
                    min(len(relative) - 1, int(np.searchsorted(relative, args.start + elapsed, side="right") - 1)),
                )
            )
            state["idx"] = idx
            pose = trace["corrected_pose"][idx]
            # Diagnostic source supplies the captured references without live-camera scheduling loss.
            return Box(
                UnitreeCtrl=dict(buttons=state["buttons"], axes=dict.fromkeys(base.AXES, 0.0), button_event=[]),
                LatentCtrl=dict(
                    valid=True,
                    person_lost=False,
                    ended=False,
                    age=0.0,
                    z=trace["z"][idx],
                    capture_time=now,
                    produced_time=now,
                    frame_id=idx,
                    source_frame_id=int(trace["frame"][idx]),
                    session_id=1,
                    sample_time=float(trace["timestamp"][idx]),
                    root_position=pose[:3],
                    root_quaternion=pose[[6, 3, 4, 5]],
                ),
            )

        def post_step_callback(self, _):
            pass

        def shutdown(self):
            pass

    controls = Controls()
    with patch.object(base, "CtrlManager", return_value=controls):
        pipeline = pipeline_registry.get(cfg.pipeline_type)(cfg)
    rows = []
    truth = []
    cached = {}
    policy = pipeline.policy.policy
    observation = policy.get_observation

    def observe(*a, **k):
        obs, extra = observation(*a, **k)
        cached["observation"] = obs.copy()
        return obs, extra

    policy.get_observation = observe
    if args.model == "c-full4":
        callback = pipeline.env.sensor_callback

        def sensor(data):
            truth.append((float(data.time), data.qpos[3:7].copy(), data.sensor("imu_ang_vel").data.copy()))
            callback(data)

        pipeline.env.sensor_callback = sensor

    def cycle(keys=None):
        state["buttons"] = keys or {}
        began = time.monotonic()
        pipeline.step()
        if state["start"] is not None:
            row = dict(
                t=began - state["start"],
                frame=state["idx"],
                q=pipeline.env.dof_pos.copy(),
                dq=pipeline.env.dof_vel.copy(),
                target=pipeline._last_q.copy(),
                root_quat=pipeline.env.base_quat.copy(),
                height=float(pipeline.env.data.qpos[2]),
                mode=pipeline.real_state,
                observation=cached.get("observation", np.full(721, np.nan)).copy(),
            )
            if args.model == "c-full4" and pipeline._estimate is not None:
                est = pipeline._estimate
                row.update(
                    estimate_time=est["timestamp"],
                    estimate_R=est["R"].copy(),
                    omega=est["omega"].copy(),
                    corrected_z=policy.last_corrected_z.copy()
                    if policy.last_corrected_z is not None
                    else np.zeros(256),
                )
                if truth:
                    nearest = min(truth[-20:], key=lambda v: abs(v[0] - est["timestamp"]))
                    true_R = Rotation.from_quat(nearest[1][[1, 2, 3, 0]]).as_matrix()
                    row["gravity_error_rad"] = np.arccos(np.clip(np.dot(true_R[2], est["R"][2]), -1, 1))
                    row["gyro_error"] = np.linalg.norm(nearest[2] - est["omega"])
                    row["truth_time_error"] = abs(nearest[0] - est["timestamp"])
            rows.append(row)
        if pipeline._fault_stop:
            raise RuntimeError(pipeline.stop_reason)
        time.sleep(max(0, 0.02 - (time.monotonic() - began)))

    def wait(target):
        until = time.monotonic() + 15
        while pipeline.real_state != target:
            if time.monotonic() > until:
                raise TimeoutError((target, pipeline.real_state))
            cycle()

    failure = None
    try:
        cycle()
        cycle({"A": True})
        wait("PREPARED")
        cycle({"Y": True})
        wait("AMO")
        for _ in range(75):
            cycle()
        cycle({"B": True})
        wait("TRACKING")
        state["start"] = time.monotonic()
        while time.monotonic() - state["start"] < args.seconds:
            cycle()
            if pipeline.env.data.qpos[2] < 0.4:
                raise RuntimeError("Simulation height below 0.4m")
    except Exception as exc:
        failure = str(exc)
    finally:
        if rows:
            keys = set.intersection(*(set(r) for r in rows))
            arrays = {k: np.asarray([r[k] for r in rows]) for k in keys}
            np.savez_compressed(out / "simulation.npz", **arrays)
            active = arrays["t"] > 2

            def metric(x):
                d = np.diff(x[active], axis=0)
                return dict(
                    step_rms=float(np.sqrt(np.mean(d * d))),
                    step_max=float(np.max(abs(d))),
                    std_rms=float(np.sqrt(np.mean(np.var(x[active], axis=0)))),
                )

            result = dict(
                robot_connected=False,
                model=args.model,
                mode=args.mode,
                failure=failure,
                samples=len(rows),
                height_min=float(arrays["height"].min()),
                q=metric(arrays["q"]),
                target=metric(arrays["target"]),
                control=pipeline.metrics(),
            )
            if "gravity_error_rad" in arrays:
                result["gravity_error_deg_p95"] = float(
                    np.rad2deg(np.percentile(arrays["gravity_error_rad"][active], 95))
                )
                result["gyro_error_p95"] = float(np.percentile(arrays["gyro_error"][active], 95))
                result["truth_time_error_max"] = float(arrays["truth_time_error"].max())
            (out / "report.json").write_text(json.dumps(result, indent=2))
            print(json.dumps({k: v for k, v in result.items() if k != "control"}), flush=True)
        pipeline.safe_stop()
        pipeline.ctrl_manager.shutdown()
        pipeline.env.shutdown()
    if failure:
        raise RuntimeError(failure)


if __name__ == "__main__":
    main()
