"""C_full4 uses the measured-state/AHRS lifecycle shared with V8."""

import numpy as np

from robojudo.pipeline import pipeline_registry
from robojudo.pipeline.ufo_v8_pipeline import UfoV8Pipeline, check_real_gate
from robojudo.video.c_full4_assets import PROTOCOL, policy_identity


@pipeline_registry.register
class UfoCFull4Pipeline(UfoV8Pipeline):
    version_label = "C_full4"
    policy_version = "c-full4"

    def _check_real_gate(self, cfg):
        cfg.env.sensor_clock = check_real_gate(cfg, identity_fn=policy_identity, protocol=PROTOCOL)

    def _send(self, target, mode, ctrl=None, blend=False):
        self._send_estimated(target, mode, ctrl, blend)
        if mode == "UFO":
            policy = self.policy.policy
            error = policy.command_yaw - policy.estimated_yaw
            self.video_metrics[-1].update(
                command_yaw_rad=policy.command_yaw,
                estimated_yaw_rad=policy.estimated_yaw,
                yaw_error_rad=float(np.arctan2(np.sin(error), np.cos(error))),
                correction_space="z",
                z_correction_l2=policy.z_correction_l2,
                corrected_z_norm=float(np.linalg.norm(policy.last_corrected_z)),
                correction_fallback_count=policy.correction_fallback_count,
                policy_sha256=policy.policy_sha256,
            )

    def metrics(self):
        result = super().metrics()
        result.update(
            correction_space="z",
            z_correction_l2=self.policy.policy.z_correction_l2,
            correction_fallback_count=self.policy.policy.correction_fallback_count,
        )
        return result
