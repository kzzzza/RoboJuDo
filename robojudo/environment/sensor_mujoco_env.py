"""Sensor-stream simulator with independent sensor production, like the real DDS stream."""

import os
import threading
import time
from collections import deque

import mujoco
import numpy as np

from robojudo.environment import env_registry
from robojudo.environment.mujoco_env import MujocoEnv


@env_registry.register
class SensorMujocoEnv(MujocoEnv):
    def __init__(self, cfg_env, device="cpu"):
        self._physics_lock = threading.RLock()
        self._physics_stop = threading.Event()
        self._physics_thread = None
        self._physics_error = None
        self.support_pose = None
        self.weigh_support = False
        self.physics_affinity = None
        self._render_times = deque(maxlen=4096)
        self._render_max_s = 0.0
        self._sensor_intervals = deque(maxlen=4096)
        self._sensor_interval_max_s = 0.0
        self._last_sensor_at = None
        super().__init__(cfg_env, device)
        self._render_data = mujoco.MjData(self.model)
        self._render_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._render_state = np.empty(mujoco.mj_stateSize(self.model, self._render_spec))
        if self.viewer is not None:
            import glfw

            self.viewer.data = self._render_data
            # Space/right belong to the control state machine. The vendor
            # pause loop would block that same main thread before R2 is read.
            self.viewer._paused = None
            glfw.make_context_current(self.viewer.window)
            glfw.swap_interval(0)

    def _snapshot_for_render(self):
        # OpenGL, vsync, event polling and video encoding must never own the
        # physics mutex. Derived render fields are rebuilt on a separate data
        # object, and viewer perturbations never overwrite newer sensor state.
        with self._physics_lock:
            mujoco.mj_getState(self.model, self.data, self._render_state, self._render_spec)
        mujoco.mj_setState(self.model, self._render_data, self._render_state, self._render_spec)
        mujoco.mj_forward(self.model, self._render_data)
        return self._render_data

    def render_frame(self):
        if self.viewer is not None and self.viewer.is_alive:
            began = time.monotonic()
            snapshot = self._snapshot_for_render()
            self.viewer.data = snapshot
            self.viewer.cam.lookat = snapshot.qpos[:3].copy()
            self.viewer.render()
            elapsed = time.monotonic() - began
            self._render_times.append(elapsed)
            self._render_max_s = max(self._render_max_s, elapsed)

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
                self._physics_thread = threading.Thread(target=self._physics, daemon=True, name="MuJoCoSensors")
                self._physics_thread.start()
        # Rendering stays on the caller/main GUI thread.
        self.render_frame()
        if self.video_recorder is not None:
            self.video_recorder.write_frame(self._snapshot_for_render())

    def _physics(self):
        deadline = time.monotonic()
        ticks = 0
        try:
            if self.physics_affinity and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, self.physics_affinity)
            while not self._physics_stop.is_set():
                with self._physics_lock:
                    if self.support_pose is not None:
                        self.data.qpos[:7] = self.support_pose
                        self.data.qvel[:6] = 0
                    if self.weigh_support:
                        # The suspension fixture must exert a force. Restoring qpos alone
                        # restarts free fall every millisecond, so an IMU sees zero g.
                        wrench = self.data.xfrc_applied[1]
                        if self.support_pose is None:
                            wrench[:] = 0.
                        else:
                            wrench[:3] = -self.model.body_subtreemass[1] * self.model.opt.gravity
                            wrench[3:] = np.cross(self.data.subtree_com[1] - self.data.xipos[1], wrench[:3])
                    self.data.ctrl = np.clip(
                        (self._target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping,
                        -self.torque_limits,
                        self.torque_limits,
                    )
                    mujoco.mj_step(self.model, self.data)
                    super().update(simple=True)
                    ticks += 1
                    if ticks % 5 == 0 and getattr(self, "sensor_callback", None) is not None:
                        now = time.monotonic()
                        if self._last_sensor_at is not None:
                            interval = now - self._last_sensor_at
                            self._sensor_intervals.append(interval)
                            self._sensor_interval_max_s = max(self._sensor_interval_max_s, interval)
                        self._last_sensor_at = now
                        self.sensor_callback(self.data)
                deadline += self.sim_dt
                self._physics_stop.wait(max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            self._physics_error = str(exc)

    def timing_metrics(self):
        with self._physics_lock:
            sensor_intervals = list(self._sensor_intervals)
            sensor_interval_max = self._sensor_interval_max_s
        return dict(
            render_samples=len(self._render_times),
            render_p99_s=float(np.percentile(self._render_times, 99)) if self._render_times else None,
            render_max_s=self._render_max_s,
            sensor_interval_p99_s=float(np.percentile(sensor_intervals, 99)) if sensor_intervals else None,
            sensor_interval_max_s=sensor_interval_max,
            p99_scope="last 4096 samples; maxima cover the full run",
        )

    def shutdown(self):
        self._physics_stop.set()
        if self._physics_thread is not None:
            self._physics_thread.join(timeout=2)
        return super().shutdown()
