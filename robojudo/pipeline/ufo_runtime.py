"""Small feedback/reference helpers shared by UFO pipelines."""

import numpy as np
from robojudo.utils.util_func import get_gravity_orientation


class UfoRuntimeMixin:
    def _latent_ctrl(self):
        return self.ctrl_manager.controllers["LatentCtrl"].inst


    def _source_reset(self):
        self.policy.policy.reset_reference()
        if self._video_mode:
            controller = self._latent_ctrl()
            if controller.cfg_ctrl.source == "file":
                controller.reset()


    def _source_play(self, enabled: bool):
        self.policy.policy.set_tracking_enabled(enabled)
        if self._video_mode:
            self._latent_ctrl().set_playing(enabled)


    def _source_done(self) -> bool:
        return self._latent_ctrl().ended if self._video_mode else self.policy.policy.motion_done


    def _check_feedback(self, env_data):
        for key, size in (("dof_pos", 29), ("dof_vel", 29), ("base_quat", 4), ("base_ang_vel", 3)):
            values = np.asarray(env_data[key], dtype=np.float64)
            if values.shape != (size,) or not np.all(np.isfinite(values)):
                raise ValueError(f"Invalid real robot feedback: {key}")
        self._feedback_valid_cycle = True


    def _attitude_is_valid(self) -> bool:
        quat = np.asarray(self.env.base_quat, dtype=np.float64)
        if quat.shape != (4,) or not np.all(np.isfinite(quat)):
            return False
        norm = np.linalg.norm(quat)
        if not np.isfinite(norm) or abs(norm - 1.0) > 0.05:
            return False
        gravity = np.asarray(get_gravity_orientation(quat / norm), dtype=np.float64)
        if gravity.shape != (3,) or not np.all(np.isfinite(gravity)):
            return False
        return bool(np.arccos(np.clip(-gravity[2], -1.0, 1.0)) <= 1.0)
