"""V7-only simulator with independent sensor production, like the real DDS stream."""

import threading
import time

import mujoco
import numpy as np

from robojudo.environment import env_registry
from robojudo.environment.mujoco_env import MujocoEnv


@env_registry.register
class V7MujocoEnv(MujocoEnv):
    def __init__(self, cfg_env, device="cpu"):
        self._physics_lock = threading.RLock()
        self._physics_stop = threading.Event()
        self._physics_thread = None
        self._physics_error = None
        self.support_pose = None
        super().__init__(cfg_env, device)

    def update(self, simple=False):
        with self._physics_lock:
            if self._physics_error is not None:
                raise RuntimeError(self._physics_error)
            return super().update(simple)

    def reborn(self, *args, **kwargs):
        with self._physics_lock:
            return super().reborn(*args, **kwargs)

    def set_gains(self, *args, **kwargs):
        with self._physics_lock:
            return super().set_gains(*args, **kwargs)

    def step(self, pd_target, hand_pose=None):
        with self._physics_lock:
            self._target = np.asarray(pd_target).copy()
            if self._physics_thread is None:
                self._physics_thread = threading.Thread(target=self._physics, daemon=True, name="V7MuJoCoSensors")
                self._physics_thread.start()
        # Rendering stays on the caller/main GUI thread.
        if self.viewer is not None:
            with self._physics_lock:
                self.render_frame()
        if self.video_recorder is not None:
            with self._physics_lock:
                self.video_recorder.write_frame(self.data)

    def _physics(self):
        deadline = time.monotonic()
        ticks = 0
        try:
            while not self._physics_stop.is_set():
                with self._physics_lock:
                    if self.support_pose is not None:
                        self.data.qpos[:7] = self.support_pose
                        self.data.qvel[:6] = 0
                    self.data.ctrl = np.clip(
                        (self._target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping,
                        -self.torque_limits,
                        self.torque_limits,
                    )
                    mujoco.mj_step(self.model, self.data)
                    super().update(simple=True)
                    ticks += 1
                    if ticks % 5 == 0 and getattr(self, "sensor_callback", None) is not None:
                        self.sensor_callback(self.data)
                deadline += self.sim_dt
                self._physics_stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            self._physics_error = str(exc)

    def shutdown(self):
        self._physics_stop.set()
        if self._physics_thread is not None:
            self._physics_thread.join(timeout=2)
        return super().shutdown()
