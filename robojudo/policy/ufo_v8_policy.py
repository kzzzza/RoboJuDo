"""Frozen M0 Actor plus a heading residual, using measured sensors and live z/yaw."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from robojudo.policy import policy_registry
from robojudo.policy.ufo_heading_policy import UfoHeadingPolicy, HISTORY, YawAlignment, heading  # noqa: F401
from robojudo.video.model_assets import digest
from robojudo.video.v8_assets import ACTOR_SHA, BACKWARD_SHA, control_profile, resolve_policy, verify_v8

class HeadingResidual(nn.Module):
    def __init__(self, bound):
        super().__init__()
        self.bound = float(bound)
        self.net = nn.Sequential(nn.Linear(725, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 29))

    def forward(self, local, z, estimated_yaw, command_yaw, fix_yaw=0.0):
        error = command_yaw - estimated_yaw - fix_yaw
        goal = torch.stack((error.sin(), error.cos(), command_yaw.sin(), command_yaw.cos()), -1)
        return self.bound * self.net(torch.cat((local, z, goal), -1)).tanh()


@policy_registry.register
class UfoV8Policy(UfoHeadingPolicy):
    observation_dim = 721

    def __init__(self, cfg_policy, device="cpu"):
        if device != "cpu":
            raise ValueError("V8 control requires CPU inference")
        super().__init__(cfg_policy, device)
        self.directory = Path(cfg_policy.model_dir).expanduser().resolve()
        self.manifest, self.inventory = verify_v8(self.directory)
        names = self.manifest["joint_names"]
        if names != self.cfg_obs_dof.joint_names or names != self.cfg_action_dof.joint_names:
            raise ValueError("V8 named joint mapping differs from the supplied contract")
        default = np.array([self.manifest["default_joint_angles"][name] for name in names])
        if not np.allclose(default, self.default_pos, atol=1e-7):
            raise ValueError("V8 default joint angles mismatch")
        self.policy_path = resolve_policy(cfg_policy.policy_path, self.directory)
        self.policy_sha256 = digest(self.policy_path)
        relative = (
            str(self.policy_path.relative_to(self.directory))
            if self.policy_path.is_relative_to(self.directory)
            else None
        )
        if relative in self.inventory and self.inventory[relative] != self.policy_sha256:
            raise ValueError("Installed V8 policy SHA mismatch")
        checkpoint = torch.load(self.policy_path, map_location="cpu", weights_only=True)
        if checkpoint.get("config", {}).get("frozen_hashes", {}).get("actor") != ACTOR_SHA:
            raise ValueError("V8 policy was trained with an incompatible frozen Actor")
        if checkpoint["config"]["frozen_hashes"].get("backward") != BACKWARD_SHA:
            raise ValueError("V8 policy was trained with an incompatible backward encoder")
        bound = float(checkpoint["config"]["residual_bound"])
        if not np.isfinite(bound) or not 0 < bound <= 1:
            raise ValueError("Invalid V8 residual bound")
        self.residual = HeadingResidual(bound).float().eval().requires_grad_(False)
        self.residual.load_state_dict(checkpoint["residual"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.residual.state_dict().values()):
            raise ValueError("Nonfinite V8 residual weights")
        self.selected_step = int(checkpoint["step"])
        options = ort.SessionOptions()
        self.actor_worker_cpu = getattr(cfg_policy, "actor_worker_cpu", None)
        self.actor_threads = 2 if self.actor_worker_cpu is not None else 1
        options.intra_op_num_threads = self.actor_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.actor_worker_cpu is not None:
            # ORT uses one-based logical processor IDs for its extra thread.
            options.add_session_config_entry("session.intra_op_thread_affinities", str(self.actor_worker_cpu + 1))
        self.actor = ort.InferenceSession(
            str(self.directory / "models/ufo_policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if [(i.name, i.shape[-1]) for i in self.actor.get_inputs()] != [("actor_obs", 721)]:
            raise ValueError("Unexpected V8 frozen Actor input contract")
        effort = np.asarray(cfg_policy.effort_limits, dtype=np.float32)
        kp = np.asarray(self.cfg_action_dof.stiffness, dtype=np.float32)
        profile = control_profile(self.directory)
        for kind, expected, actual in (
            ("kp", profile["kp"], kp),
            ("kd", profile["kd"], self.cfg_action_dof.damping),
            ("effort_limits", profile["effort_limits"], effort),
        ):
            if not np.allclose(expected, actual, atol=1e-6):
                raise ValueError(f"V8 {kind} differs from the deployment contract")
        if (profile["action_scale"], profile["normalization"], profile["action_clip"]) != (0.25, 5.0, 5.0):
            raise ValueError("Unexpected V8 action scaling contract")
        self.target_scale = 0.25 * effort / kp
        self.reset()

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (721,) or not np.isfinite(obs).all():
            raise ValueError("Invalid V8 Actor input")
        base = np.asarray(self.actor.run(None, {"actor_obs": obs[None]})[0], dtype=np.float32)
        with torch.inference_mode():
            delta = self.residual(
                torch.from_numpy(obs[None, :465]),
                torch.from_numpy(obs[None, 465:]),
                torch.tensor([self.estimated_yaw], dtype=torch.float32),
                torch.tensor([self.command_yaw], dtype=torch.float32),
                torch.tensor([self.fix_yaw], dtype=torch.float32),
            ).numpy()
        if (
            base.shape != (1, 29)
            or delta.shape != (1, 29)
            or not np.isfinite(base).all()
            or not np.isfinite(delta).all()
        ):
            raise ValueError("Invalid V8 base/residual output")
        action = np.clip(base[0] + delta[0], -1, 1)
        self.last_base, self.last_residual, self.last_combined = base[0].copy(), delta[0].copy(), action.copy()
        # Wrapper adds default once; actual blended/guarded targets commit history.
        return 5 * action * self.target_scale

    def post_step_callback(self, commands=None):
        pass
