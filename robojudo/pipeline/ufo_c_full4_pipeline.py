"""C_full4 uses the measured-state/AHRS lifecycle for heading-conditioned control."""

import numpy as np

from robojudo.pipeline import pipeline_registry
from robojudo.pipeline.ufo_heading_pipeline import UfoHeadingPipeline


@pipeline_registry.register
class UfoCFull4Pipeline(UfoHeadingPipeline):
    version_label = "C_full4"
    policy_version = "c-full4"


    def _send(self, target, mode, ctrl=None, blend=False):
        self._send_estimated(target, mode, ctrl, blend)
        if mode == "UFO":
            policy = self.policy.policy
            self.video_metrics[-1].update(
                **policy.yaw_metrics(),
                correction_space="z",
                yaw_blend_mode=policy.yaw_blend.mode,
                yaw_blend_strength=policy.yaw_blend.strength,
                yaw_blend_fallbacks=policy.yaw_blend.fallbacks,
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
