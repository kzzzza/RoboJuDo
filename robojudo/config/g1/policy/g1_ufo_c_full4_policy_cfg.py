"""Selected16000 z-correction control configuration."""

from robojudo.video.c_full4_assets import DEFAULT_POLICY, MODEL_DIR

from .g1_ufo_v8_policy_cfg import G1UfoV8PolicyCfg


class G1UfoCFull4PolicyCfg(G1UfoV8PolicyCfg):
    policy_type: str = "UfoCFull4Policy"
    model_dir: str = str(MODEL_DIR)
    policy_path: str = str(DEFAULT_POLICY)
