"""Matched 50 Hz task policies and the opt-in 192M unified video policy."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from robojudo.config.g1.policy.g1_ufo_c_full4_policy_cfg import G1UfoCFull4PolicyCfg
from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy, ZCorrection
from robojudo.policy.ufo_heading_policy import UfoHeadingPolicy
from robojudo.policy.yaw_blend import YawBlend
from robojudo.policy import policy_registry
from robojudo.video.c_full4_assets import ACTOR_SHA, BACKWARD_SHA
from robojudo.video.model_assets import digest

STABLE_INTERFACE = "7eb052a338a693c17d2434951bdc48d75e0a37e6a7e34244ab7ec738e191a97e"
NEW_SOURCE = "78a13e1d61c6e94a77c1cc177381a3fc6b944d2e82ca9640682abca8a56be081"
NEW_MANIFEST = "52dda4c8d5486fd44807020f9c2b62cc24471062f8463398e2e6d1f96999f047"
NEW_B = "c87418625c12f6807f6cf33999f2b9b2be5ee779e431e38e8fbd840f986248c4"
NEW_ACTOR = "31b3be1bd8fa9190a3253140378cfaa52d878175322a027d6da30cb8091a8e04"
NEW_C = "831ad59cb9fb5af1d76c7ede1a4d180fd7ed63decba86ee07d007e3273c815ee"
NEW_WM = "e7900421a022fbd7c556470386c5b809818dbb4ef49351f8389ed82bc3e41fd0"


def _verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Wrong task model SHA-256 for {path.name}")
    return path


def _session(path, expected, inputs, outputs, new, worker=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if worker is not None:
        opts.intra_op_num_threads = 2
        opts.add_session_config_entry("session.intra_op_thread_affinities", str(worker + 1))
    session = ort.InferenceSession(
        str(_verified(path, expected)), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    if new and session.get_modelmeta().custom_metadata_map.get("source_sha256") != NEW_SOURCE:
        raise ValueError("Mixed 192M latent spaces")
    for tensors, contract in ((session.get_inputs(), inputs), (session.get_outputs(), outputs)):
        if {item.name: item.shape[-1] for item in tensors} != contract:
            raise ValueError("Unexpected task model dimensions")
    return session


class _TaskPolicy(UfoCFull4Policy):
    """Original history, yaw alignment and record_applied, including the exact stable+C path."""

    def __init__(self, model, directory, yaw, *, cfg=None):
        self.model_name = model
        self.yaw_enabled = yaw
        stable = model == "stable"
        self.actor_sha256 = ACTOR_SHA if stable else NEW_ACTOR
        self.backward_sha256 = BACKWARD_SHA if stable else NEW_B
        self.directory = directory
        actor = directory / ("models/ufo_policy.onnx" if stable else "model/actor.onnx")
        checkpoint = directory / ("best.pt" if stable else "heading.pt")
        cfg = cfg or G1UfoCFull4PolicyCfg(
            model_dir=str(directory), policy_path=str(checkpoint if yaw else actor), actor_worker_cpu=None
        )
        if stable and yaw:
            super().__init__(cfg, device="cpu")
            return

        # The original constructor loads selected16000. A different latent space or
        # a disabled correction must never read that checkpoint.
        self.yaw_blend = YawBlend(cfg.yaw_blend)
        UfoHeadingPolicy.__init__(self, cfg, device="cpu")
        self.actor_worker_cpu = cfg.actor_worker_cpu
        self.actor_threads = 2 if self.actor_worker_cpu is not None else 1
        self.policy_path = checkpoint if yaw else actor
        self.policy_sha256 = NEW_C if yaw else self.actor_sha256
        self.selected_step = 14000 if yaw else 0
        scale = 0.25 * np.asarray(cfg.effort_limits) / np.asarray(self.cfg_action_dof.stiffness)
        if stable:
            meta = json.loads(_verified(directory / "INTERFACE.json", STABLE_INTERFACE).read_text())
            names = meta["joint_names"]
            self.target_scale = np.asarray(meta["pd_scale"], dtype=np.float32)
            if not np.allclose(meta["pd_offset"], self.default_pos, atol=1e-7, rtol=0):
                raise ValueError("Unexpected stable default pose")
        else:
            meta = json.loads(_verified(directory / "model/manifest.json", NEW_MANIFEST).read_text())
            if meta["source_sha256"] != NEW_SOURCE or not meta["parity"]["passed"]:
                raise ValueError("Invalid 192M policy")
            names = meta["control_joint_names"]
            self.target_scale = scale.astype(np.float32)
        if names != self.cfg_obs_dof.joint_names or names != self.cfg_action_dof.joint_names:
            raise ValueError("Task policy joint order mismatch")
        if not np.allclose(self.target_scale, scale, atol=1e-6, rtol=0):
            raise ValueError("Task policy action scale mismatch")
        self.manifest = dict(
            meta, joint_names=names, pd_offset=self.default_pos.tolist(), pd_scale=self.target_scale.tolist(),
            actor_sha256=self.actor_sha256, backward_sha256=self.backward_sha256,
            selected_step=self.selected_step, checkpoint_sha256=NEW_C if yaw else None,
            policy_hz=50, imu_hz=200,
        )
        self.actor = _session(actor, self.actor_sha256, {"actor_obs": 721}, {"action": 29},
                              not stable, worker=self.actor_worker_cpu)
        self.correction = None
        self._initial_fallback_count = 0
        if yaw:
            state = torch.load(_verified(checkpoint, NEW_C), map_location="cpu", weights_only=True)
            if (state["policy_sha256"], state["wm_sha256"], state["step"]) != (NEW_SOURCE, NEW_WM, 14000):
                raise ValueError("Incompatible 192M correction")
            self.correction = ZCorrection().eval().requires_grad_(False)
            self.correction.load_state_dict(state["correction"], strict=True)
            if self.correction_fallback_count or not all(
                torch.isfinite(v).all() for v in self.correction.state_dict().values()
            ):
                raise ValueError("Invalid 192M correction")
        self.reset()

    @property
    def correction_fallback_count(self):
        return super().correction_fallback_count if self.yaw_enabled else 0

    def get_action(self, obs):
        if self.yaw_enabled:
            return super().get_action(obs)
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (721,) or not np.isfinite(obs).all():
            raise ValueError("Invalid task observation")
        raw = self.actor.run(["action"], {"actor_obs": obs[None]})[0][0]
        if raw.shape != (29,) or not np.isfinite(raw).all():
            raise ValueError("Invalid task action")
        self.last_corrected_z = obs[465:].copy()
        self.z_correction_l2 = 0.0
        self.last_raw_action = raw.copy()
        self.last_combined = np.clip(raw, -1, 1)
        return 5 * self.last_combined * self.target_scale


def _new_backward(directory):
    return _session(directory / "model/backward_encoder.onnx", NEW_B,
                    {"state": 64, "privileged_state": 463}, {"z": 256}, True)


@policy_registry.register
class Ufo192Policy(_TaskPolicy):
    """One matched 192M Actor, B and heading correction before entering SDK control."""

    def __init__(self, cfg_policy, device="cpu"):
        directory = Path(cfg_policy.model_dir).expanduser().resolve()
        if device != "cpu" or Path(cfg_policy.policy_path).resolve() != directory / "heading.pt":
            raise ValueError("192m requires CPU inference and its own heading.pt")
        reference = G1UfoCFull4PolicyCfg()
        for field in ("obs_dof", "action_dof", "effort_limits", "freq", "history_length"):
            if getattr(cfg_policy, field) != getattr(reference, field):
                raise ValueError(f"192m G1 deployment contract mismatch: {field}")
        super().__init__("192m", directory, True, cfg=cfg_policy)
        self.video_backward = _new_backward(directory)


def make_task_policy(model, stable_dir, stable_b, new_assets, yaw):
    """Return a RoboJuDo policy and its B session. Only the selected assets are opened."""
    if model not in ("stable", "192m") or not isinstance(yaw, bool):
        raise ValueError("Choose stable or 192m and an explicit boolean yaw setting")
    new = model == "192m"
    directory = Path(new_assets if new else stable_dir).expanduser().resolve()
    backward = _new_backward(directory) if new else _session(
        Path(stable_b).expanduser(), BACKWARD_SHA, {"state": 64, "privileged_state": 463}, {"z": 256}, False
    )
    return _TaskPolicy(model, directory, yaw), backward
