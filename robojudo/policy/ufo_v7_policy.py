"""V7 proprio_v3 Actor: sensor estimates and an externally enabled live reference."""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from robojudo.policy import Policy, policy_registry
from robojudo.video.model_assets import verify_v7

HISTORY = (("actions", 29), ("base_ang_vel", 3), ("dof_pos", 29), ("dof_vel", 29), ("projected_gravity", 3))


class RootAlignment:
    def __init__(self, estimate, source):
        Rv = Rotation.from_quat(np.asarray(source["root_quaternion"])[[1, 2, 3, 0]]).as_matrix()
        self.R = estimate["R"] @ Rv.T
        self.offset = estimate["p"] - self.R @ source["root_position"]
        self.session = source["session_id"]
        self.sequence = source["frame_id"]
        self.sample_time = source["sample_time"]
        self.position = estimate["p"].copy()
        self.rotation = estimate["R"].copy()
        self.velocity = np.zeros(2)

    def update(self, source):
        if source["session_id"] != self.session:
            raise ValueError("Visual session changed; a new B calibration is required")
        if source["frame_id"] == self.sequence:
            return self.position, self.rotation, self.velocity
        dt = source["sample_time"] - self.sample_time
        if source["frame_id"] < self.sequence or dt <= 0:
            raise ValueError("Out-of-order global reference")
        position = self.R @ source["root_position"] + self.offset
        self.velocity = (position - self.position)[:2] / dt
        self.position = position
        Rv = Rotation.from_quat(np.asarray(source["root_quaternion"])[[1, 2, 3, 0]]).as_matrix()
        self.rotation = self.R @ Rv
        self.sequence, self.sample_time = source["frame_id"], source["sample_time"]
        return self.position, self.rotation, self.velocity


@policy_registry.register
class UfoV7Policy(Policy):
    observation_dim = 481

    def __init__(self, cfg_policy, device="cpu"):
        super().__init__(cfg_policy, device)
        self.directory = Path(cfg_policy.model_dir)
        self.manifest = verify_v7(self.directory)
        if (
            self.cfg_obs_dof.joint_names != self.manifest["joint_names"]
            or self.cfg_action_dof.joint_names != self.manifest["joint_names"]
        ):
            raise ValueError("V7 joint order mismatch")
        for key, configured in (
            ("default_q", self.default_pos),
            ("kp", self.cfg_action_dof.stiffness),
            ("kd", self.cfg_action_dof.damping),
        ):
            if not np.allclose(self.manifest[key], configured, atol=1e-6):
                raise ValueError(f"V7 deployment profile mismatch: {key}")
        self.actor = torch.jit.load(str(self.directory / "actor.pt"), map_location="cpu").eval()
        self.target_scale = np.array(self.manifest["action_target_scale"], dtype=np.float32)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(29, dtype=np.float32)
        self.history = {k: deque((np.zeros(n, dtype=np.float32) for _ in range(4)), maxlen=4) for k, n in HISTORY}
        self.alignment = None
        self.sensor = None
        self.local = None
        self.z = np.zeros(256, dtype=np.float32)
        self.z[0] = 16.0

    def set_tracking_enabled(self, enabled):
        pass  # Enable/clock ownership belongs exclusively to the pipeline.

    def get_init_dof_pos(self):
        return self.default_pos.copy()

    def update_sensor(self, estimate):
        self.sensor = estimate
        R = estimate["R"]
        self.local = dict(
            actions=self.last_action.copy(),
            base_ang_vel=estimate["omega"].astype(np.float32) * 0.25,
            dof_pos=(estimate["q"] - self.default_pos).astype(np.float32),
            dof_vel=estimate["dq"].astype(np.float32),
            projected_gravity=(R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32),
        )
        self.history_before = np.concatenate([np.concatenate(self.history[k]) for k, _ in HISTORY])
        for key, _ in HISTORY:
            self.history[key].appendleft(self.local[key].copy())

    def anchor(self, estimate, source):
        self.alignment = RootAlignment(estimate, source)

    def record_applied(self, target):
        # Use the last successfully sent, blended and guarded target, even in AMO.
        action = (np.asarray(target) - self.default_pos) / (5 * self.target_scale)
        self.last_action = np.clip(action * 5, -5, 5).astype(np.float32)

    def get_observation(self, env_data, ctrl_data):
        if self.sensor is None or self.alignment is None:
            raise ValueError("V7 estimate/reference is not initialized")
        s = self.sensor
        command, rotation, velocity = self.alignment.update(ctrl_data["LatentCtrl"])
        yaw = np.arctan2(s["R"][1, 0], s["R"][0, 0])
        ref_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        c, sn = np.cos(yaw), np.sin(yaw)
        to_yaw = np.array([[c, sn], [-sn, c]])
        error = command - s["p"]
        error[:2] = to_yaw @ error[:2]
        error[:2] /= max(np.linalg.norm(error[:2]), 1.0)
        error[2] = np.clip(error[2], -1, 1)
        v = s["v"].copy()
        v[:2] = to_yaw @ v[:2]
        v /= max(np.linalg.norm(v) / 5, 1.0)
        x = self.local
        state = np.concatenate([x["dof_pos"], x["dof_vel"], x["projected_gravity"], x["base_ang_vel"]])
        obs = np.concatenate(
            [
                state,
                self.last_action,
                self.history_before,
                [0.0, 0.0, np.clip(s["p"][2], 0, 2), np.sin(yaw), np.cos(yaw)],
                error,
                [np.sin(ref_yaw - yaw), np.cos(ref_yaw - yaw)],
                v,
                to_yaw @ velocity,
                [s["rho"]],
            ]
        ).astype(np.float32)
        self.z = np.asarray(ctrl_data["LatentCtrl"]["z"], dtype=np.float32)
        if obs.shape != (481,) or not np.isfinite(obs).all() or self.z.shape != (256,) or not np.isfinite(self.z).all():
            raise ValueError("Invalid V7 observation")
        return obs, {}

    def get_action(self, obs):
        with torch.inference_mode():
            action = self.actor(
                torch.from_numpy(np.asarray(obs, dtype=np.float32)[None]), torch.from_numpy(self.z[None])
            )[0].numpy()
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Invalid V7 Actor output")
        # PolicyWrapper adds default_pos once. Histories are committed after sending.
        return np.clip(action * 5, -5, 5) * self.target_scale

    def post_step_callback(self, commands=None):
        pass
