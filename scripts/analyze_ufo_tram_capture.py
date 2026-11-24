"""Attribute captured static-reference variation to pose, B velocity features and policy inputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    args = parser.parse_args()
    path = Path(args.capture)
    data = np.load(path / "trace.npz", allow_pickle=False)
    meta = json.loads((path / "capture.json").read_text())
    t = data["finished_at"] - meta["first_valid"]
    torch.set_num_threads(1)
    from robojudo.config.config_manager import ConfigManager
    from robojudo.policy import policy_registry
    from robojudo.video.tram_assets import resolve_tram_b_model

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    b = ort.InferenceSession(str(resolve_tram_b_model(None)), sess_options=options, providers=["CPUExecutionProvider"])
    state = data["B_state"].copy()
    priv = data["B_privileged_state"].copy()
    z_recomputed = b.run(None, {"state": state, "privileged_state": priv})[0]
    state[:, 29:58] = 0
    state[:, 61:64] = 0
    priv[:, 277:] = 0
    z_zero_velocity = b.run(None, {"state": state, "privileged_state": priv})[0]
    # Diagnostic ablations only. Keep FK/feature packing identical to deployment.
    from robojudo.video.tram_causal_b import CausalEncoder

    sys.path.insert(0, str(ROOT / ".local/ufo_tram"))
    from bridge import G1CommandStream

    encoder = CausalEncoder(G1CommandStream(ROOT / ".local/ufo_tram/control", b_model=resolve_tram_b_model(None)))
    poses = data["corrected_pose"].astype(np.float64)
    no_ik = poses.copy()
    no_ik[:, 7:] = data["world_pose"][:, 7:]
    smooth = poses.copy()
    tau = 0.15
    for i in range(1, len(poses)):
        alpha = -np.expm1(-(data["timestamp"][i] - data["timestamp"][i - 1]) / tau)
        smooth[i] = smooth[i - 1] + alpha * (poses[i] - smooth[i - 1])
        previous = Rotation.from_quat(smooth[i - 1, 3:7])
        delta = previous.inv() * Rotation.from_quat(poses[i, 3:7])
        smooth[i, 3:7] = (previous * Rotation.from_rotvec(alpha * delta.as_rotvec())).as_quat()
    embeddings = {"live": data["z"], "zero_reference_velocity": z_zero_velocity}
    for label, sequence in [("reencoded", poses), ("no_joint_ik", no_ik), ("pose_ema_150ms", smooth)]:
        encoder.reset()
        embeddings[label] = np.stack(
            [encoder.push(p, float(ts)).z for p, ts in zip(sequence, data["timestamp"], strict=False)]
        )
    targets = {}
    yaw = np.unwrap(Rotation.from_quat(data["corrected_pose"][:, 3:7]).as_euler("xyz")[:, 2])
    for version, suffix in [("m0", ""), ("c-full4", "_c_full4")]:
        cfg = ConfigManager("g1_ufo_video_camera" + suffix).get_cfg()
        policy = policy_registry.get(cfg.policy.policy_type)(cfg.policy)
        obs = np.zeros(721, np.float32)
        obs[60] = -1
        # Four consistent static gravity history frames; remaining robot input fixed at default.
        obs[453:465] = np.tile([0, 0, -1], 4)
        for label, zs in embeddings.items():
            output = []
            for i, z in enumerate(zs):
                obs[465:] = z
                if version == "c-full4":
                    policy.command_yaw = float(yaw[i] - yaw[0])
                    policy.estimated_yaw = 0.0
                output.append(policy.get_action(obs) + policy.default_pos)
            targets[version + "_" + label] = np.stack(output)

    def stats(x):
        delta = np.diff(x, axis=0)
        return dict(
            std_rms=float(np.sqrt(np.mean(np.var(x, axis=0)))),
            step_rms=float(np.sqrt(np.mean(delta * delta))),
            step_max=float(np.max(np.abs(delta))),
            step_l2_p95=float(np.percentile(np.linalg.norm(delta.reshape(len(delta), -1), axis=1), 95)),
        )

    result = {
        "robot_connected": False,
        "predictions": len(t),
        "B_recompute_max_abs": float(np.max(abs(z_recomputed - data["z"]))),
        "pose_reencode_max_abs": float(np.max(abs(embeddings["reencoded"] - data["z"]))),
        "note": (
            "Only first static segment is motion-confirmed. Later scheduled phases do not match delayed chat prompts; "
            "do not treat them as static."
        ),
        "ablations_note": (
            "No-joint-IK retains recorded root correction; "
            "velocity-zeroing and 150ms causal pose EMA are diagnostic only. "
            "Fixed-robot targets are not a closed-loop safety validation."
        ),
        "phases": {},
    }
    for phase, start, end in [
        ("still1", 5, 25),
        ("sim_reference_interval", 8, 20),
        ("scheduled_slow_arm", 25, 40),
        ("scheduled_still2", 42, 55),
    ]:
        mask = (t >= start) & (t < end)
        if mask.sum() < 3:
            continue
        p = dict(
            n=int(mask.sum()),
            dt_p50=float(np.median(np.diff(data["timestamp"][mask]))),
            raw_joints=stats(data["raw_dof"][mask]),
            world_joints=stats(data["world_pose"][mask, 7:]),
            corrected_joints=stats(data["corrected_pose"][mask, 7:]),
            ik_delta=stats(data["ik_delta"][mask]),
            z=stats(data["z"][mask]),
            z_zero_velocity=stats(z_zero_velocity[mask]),
            dq_abs_p95=float(np.percentile(abs(data["B_state"][mask, 29:58]), 95)),
            yaw_range_deg=float(np.rad2deg(np.ptp(yaw[mask]))),
            root_height_range_m=float(np.ptp(data["corrected_pose"][mask, 2])),
        )
        p["targets_fixed_robot_input"] = {key: stats(value[mask]) for key, value in targets.items()}
        p["embeddings"] = {key: stats(value[mask]) for key, value in embeddings.items()}
        result["phases"][phase] = p
    np.savez_compressed(
        path / "ablations.npz",
        t=t,
        yaw=yaw,
        z_zero_velocity=z_zero_velocity,
        **{"z_" + k: v for k, v in embeddings.items()},
        **targets,
    )
    (path / "analysis.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
