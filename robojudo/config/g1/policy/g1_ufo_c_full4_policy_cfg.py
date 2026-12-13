"""Selected16000 z-correction control configuration."""

from typing import Literal

from robojudo.video.c_full4_assets import DEFAULT_POLICY, MODEL_DIR

from .g1_ufo_m0_policy_cfg import G1UfoM0PolicyCfg


class G1UfoCFull4PolicyCfg(G1UfoM0PolicyCfg):
    policy_type: str = "UfoCFull4Policy"
    yaw_blend: Literal["full", "mid", "adaptive"] = "full"
    model_dir: str = str(MODEL_DIR)
    policy_path: str = str(DEFAULT_POLICY)
    actor_worker_cpu: int | None = None
    latent_source: str = "controller"
