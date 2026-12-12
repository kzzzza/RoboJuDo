"""UFO lifecycle parameters; deployment configs compose policies and environments."""
from pydantic import Field
from robojudo.pipeline.pipeline_cfgs import RlPipelineCfg
from robojudo.config.g1.policy.g1_amo_policy_cfg import G1AmoPolicyCfg


class G1UfoAmoPipelineCfg(RlPipelineCfg):
    amo_policy: G1AmoPolicyCfg = G1AmoPolicyCfg()
    init_seconds: float = Field(default=3.0, gt=0)
    switch_seconds: float = Field(default=.5, gt=0)
    settle_seconds: float = Field(default=.5, gt=0)
    visual_reset_timeout_s: float = Field(default=5., gt=0)
    neutral_seconds: float = Field(default=.5, gt=0)
    stick_deadzone: float = Field(default=.1, gt=0, lt=1)


class G1UfoV8PipelineCfg(G1UfoAmoPipelineCfg):
    estimate_timeout_s: float = Field(default=.15, gt=0, allow_inf_nan=False)
    visual_timeout_s: float = .2
    calibration_timeout_s: float = 10.


class G1UfoCFull4PipelineCfg(G1UfoV8PipelineCfg):
    pass
