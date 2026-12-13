"""Selected16000 heading-conditioned z correction followed by the frozen M0 Actor."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from robojudo.policy import policy_registry
from robojudo.policy.yaw_blend import YawBlend
from robojudo.policy.ufo_heading_policy import UfoHeadingPolicy
from robojudo.video.c_full4_assets import load_checkpoint, resolve_policy, verify_c_full4
from robojudo.video.model_assets import digest


class ZCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(725, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 256))
        self.register_buffer("fallback_count", torch.zeros((), dtype=torch.int64))

    def forward(self, local, z, estimated_yaw, command_yaw, fix_yaw=0.0):
        error = command_yaw - estimated_yaw - fix_yaw
        goal = torch.stack((error.sin(), error.cos(), command_yaw.sin(), command_yaw.cos()), -1)
        u = z + self.net(torch.cat((local, z, goal), -1))
        nu, nz = u.norm(dim=-1, keepdim=True), z.norm(dim=-1, keepdim=True)
        fallback = nu < 1e-6
        self.fallback_count.add_(fallback.sum())
        candidate = u / (nu.clamp_min(1e-6) / nz.clamp_min(1e-6))
        return torch.where(fallback, z, candidate)


@policy_registry.register
class UfoCFull4Policy(UfoHeadingPolicy):
    def __init__(self, cfg_policy, device="cpu"):
        if device != "cpu":
            raise ValueError("C_full4 control requires CPU inference")
        self.yaw_blend = YawBlend(getattr(cfg_policy, "yaw_blend", "full"))
        super().__init__(cfg_policy, device)
        self.directory = Path(cfg_policy.model_dir).expanduser().resolve()
        self.manifest = verify_c_full4(self.directory)
        names = self.manifest["joint_names"]
        if names != self.cfg_obs_dof.joint_names or names != self.cfg_action_dof.joint_names:
            raise ValueError("C_full4 named joint mapping differs from the supplied contract")
        if not np.allclose(self.manifest["pd_offset"], self.default_pos, atol=1e-7, rtol=0):
            raise ValueError("C_full4 default joint angles mismatch")
        for kind, actual in [("stiffness", self.cfg_action_dof.stiffness), ("damping", self.cfg_action_dof.damping)]:
            profile = self.manifest["training_" + kind]
            expected = [next(v for key, v in profile.items() if key + "_joint" in name) for name in names]
            if not np.allclose(expected, actual, atol=1e-6, rtol=0):
                raise ValueError(f"C_full4 {kind} differs from the deployment contract")
        self.target_scale = np.asarray(self.manifest["pd_scale"], dtype=np.float32)
        effort_scale = 0.25 * np.asarray(cfg_policy.effort_limits) / np.asarray(self.cfg_action_dof.stiffness)
        if not np.allclose(effort_scale, self.target_scale, atol=1e-6, rtol=0):
            raise ValueError("C_full4 effort limits differ from the deployment contract")
        self.policy_path = resolve_policy(cfg_policy.policy_path, self.directory)
        self.policy_sha256 = digest(self.policy_path)
        checkpoint = load_checkpoint(self.policy_path)
        self.selected_step = int(checkpoint["state"]["step"])
        self.correction = ZCorrection().float().eval().requires_grad_(False)
        self.correction.load_state_dict(checkpoint["correction"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.correction.state_dict().values()):
            raise ValueError("Nonfinite C_full4 correction weights")
        self._initial_fallback_count = int(self.correction.fallback_count)
        options = ort.SessionOptions()
        self.actor_worker_cpu = getattr(cfg_policy, "actor_worker_cpu", None)
        self.actor_threads = 2 if self.actor_worker_cpu is not None else 1
        options.intra_op_num_threads = self.actor_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.actor_worker_cpu is not None:
            options.add_session_config_entry("session.intra_op_thread_affinities", str(self.actor_worker_cpu + 1))
        self.actor = ort.InferenceSession(
            str(self.directory / "models/ufo_policy.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        if [(i.name, i.shape[-1]) for i in self.actor.get_inputs()] != [("actor_obs", 721)] or [
            (o.name, o.shape[-1]) for o in self.actor.get_outputs()
        ] != [("action", 29)]:
            raise ValueError("Unexpected C_full4 frozen Actor contract")
        self.reset()

    def reset(self):
        super().reset()
        self.yaw_blend.reset()
        self.last_corrected_z = None
        self.last_raw_action = None
        self.z_correction_l2 = 0.0

    def anchor(self, estimate, source):
        super().anchor(estimate, source)
        self.yaw_blend.reset()

    @property
    def correction_fallback_count(self):
        return int(self.correction.fallback_count) - self._initial_fallback_count

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (721,) or not np.isfinite(obs).all():
            raise ValueError("Invalid C_full4 Actor input")
        with torch.inference_mode():
            corrected = self.correction(
                torch.from_numpy(obs[None, :465]),
                torch.from_numpy(obs[None, 465:]),
                torch.tensor([self.estimated_yaw], dtype=torch.float32),
                torch.tensor([self.command_yaw], dtype=torch.float32),
                torch.tensor([self.fix_yaw], dtype=torch.float32),
            ).numpy()
        if corrected.shape != (1, 256) or not np.isfinite(corrected).all():
            raise ValueError("Invalid C_full4 corrected z")
        if self.yaw_blend.mode != "full":
            corrected = self.yaw_blend.apply(
                obs[None, 465:], corrected, self.command_yaw, self.estimated_yaw, self.fix_yaw
            )
            if not np.isfinite(corrected).all() or abs(float(np.linalg.norm(corrected)) - 16.0) > .002:
                raise ValueError("Invalid C_full4 blended z")
        actor_obs = np.concatenate((obs[None, :465], corrected), axis=-1)
        raw = np.asarray(self.actor.run(None, {"actor_obs": actor_obs})[0], dtype=np.float32)
        if raw.shape != (1, 29) or not np.isfinite(raw).all():
            raise ValueError("Invalid C_full4 Actor output")
        self.last_corrected_z = corrected[0].copy()
        self.z_correction_l2 = float(np.linalg.norm(corrected[0] - obs[465:]))
        self.last_raw_action = raw[0].copy()
        self.last_combined = np.clip(raw[0], -1, 1)
        # The wrapper adds the default once. Only the actual sent target is committed.
        # Existing G1 feedback is already in joint coordinates: encoder_bias = 0.
        return 5 * self.last_combined * self.target_scale

    def post_step_callback(self, commands=None):
        pass
