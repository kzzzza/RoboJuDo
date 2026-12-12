"""Environments exposing ordered raw samples to independent estimators."""
from pydantic import Field
from .g1_ufo_m0_env_cfg import G1UfoM0MujocoEnvCfg, G1UfoWorkstationEnvCfg


class G1SensorMujocoEnvCfg(G1UfoM0MujocoEnvCfg):
    env_type: str = "SensorMujocoEnv"
    sim_dt: float = .001
    sim_decimation: int = 20


class G1SensorWorkstationEnvCfg(G1UfoWorkstationEnvCfg):
    raw_sensor_stream: bool = True
    sensor_clock: str = "tick"
    feedback_timeout_s: float = Field(default=.3, gt=0, allow_inf_nan=False)
