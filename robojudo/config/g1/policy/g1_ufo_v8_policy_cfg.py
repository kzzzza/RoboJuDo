"""Heading-residual policy configuration, independent of deployment transport."""
from .g1_ufo_m0_policy_cfg import G1UfoM0PolicyCfg
from robojudo.video.v8_assets import V8_DIR, DEFAULT_POLICY


class G1UfoV8PolicyCfg(G1UfoM0PolicyCfg):
    policy_type: str = "UfoV8Policy"
    model_dir: str = str(V8_DIR)
    policy_path: str = str(DEFAULT_POLICY)
    actor_worker_cpu: int | None = None
    latent_source: str = "controller"
