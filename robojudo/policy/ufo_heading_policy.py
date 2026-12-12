"""Shared measured-state history and startup-relative yaw for heading policies."""

from collections import deque

import numpy as np

from robojudo.policy import Policy

HISTORY = (("actions", 29), ("base_ang_vel", 3), ("dof_pos", 29), ("dof_vel", 29), ("projected_gravity", 3))


def heading(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("Invalid heading reference wxyz quaternion")
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class YawAlignment:
    """B defines startup yaw=0; only new atomic z/root packets advance the goal."""

    def __init__(self, source):
        self.session = source["session_id"]
        self.sequence = source["frame_id"]
        self.sample_time = float(source["sample_time"])
        self.previous = heading(source["root_quaternion"])
        self.value = 0.0

    def update(self, source):
        if source["session_id"] != self.session:
            raise ValueError("Visual session changed; press B to recalibrate the heading policy")
        if source["frame_id"] == self.sequence:
            return self.value
        if source["frame_id"] < self.sequence or source["sample_time"] <= self.sample_time:
            raise ValueError("Out-of-order Heading yaw reference")
        yaw = heading(source["root_quaternion"])
        self.value += float(np.arctan2(np.sin(yaw - self.previous), np.cos(yaw - self.previous)))
        self.previous = yaw
        self.sequence, self.sample_time = source["frame_id"], float(source["sample_time"])
        return self.value


class UfoHeadingPolicy(Policy):
    observation_dim = 721

    def reset(self):
        self.last_action = np.zeros(29, np.float32)
        self.history = {k: deque((np.zeros(n, np.float32) for _ in range(4)), maxlen=4) for k, n in HISTORY}
        self.sensor = None
        self.alignment = None
        self.command_yaw = 0.0
        self.estimated_yaw = 0.0
        self.fix_yaw = 0.0
        self.last_base = self.last_residual = self.last_combined = None

    def set_tracking_enabled(self, enabled):
        pass

    def get_init_dof_pos(self):
        return self.default_pos.copy()

    def update_sensor(self, estimate):
        self.sensor = estimate

    def anchor(self, estimate, source):
        self.alignment = YawAlignment(source)
        self.fix_yaw = 0.0  # A new AHRS/reference calibration invalidates the old trim.
        # AHRS was initialized by the new calibration epoch; do not reset it here.
        # History has no unexecuted Actor predictions from AMO/calibration phases.
        self.history = {k: deque((np.zeros(n, np.float32) for _ in range(4)), maxlen=4) for k, n in HISTORY}

    def adjust_yaw_fix(self, delta):
        value = self.fix_yaw + float(delta)
        if not np.isfinite(value):
            raise ValueError("Nonfinite manual yaw compensation")
        self.fix_yaw = value

    def yaw_metrics(self):
        raw = self.command_yaw - self.estimated_yaw
        corrected = raw - self.fix_yaw
        return dict(
            command_yaw_rad=self.command_yaw,
            estimated_yaw_rad=self.estimated_yaw,
            fix_yaw_rad=self.fix_yaw,
            raw_yaw_error_rad=float(np.arctan2(np.sin(raw), np.cos(raw))),
            yaw_error_rad=float(np.arctan2(np.sin(corrected), np.cos(corrected))),
        )

    def record_applied(self, target):
        self.last_action = np.clip((np.asarray(target) - self.default_pos) / self.target_scale, -5, 5).astype(
            np.float32
        )

    def get_observation(self, env_data, ctrl_data):
        if self.sensor is None or self.alignment is None or not self.sensor["ready"]:
            raise ValueError("Heading has no calibrated sensor/reference snapshot")
        source = ctrl_data["LatentCtrl"]
        self.command_yaw = self.alignment.update(source)
        s = self.sensor
        rotation = np.asarray(s["R"])
        self.estimated_yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        values = dict(
            actions=self.last_action.copy(),
            base_ang_vel=np.asarray(s["omega"], dtype=np.float32) * 0.25,
            dof_pos=np.asarray(s["q"], dtype=np.float32) - self.default_pos.astype(np.float32),
            dof_vel=np.asarray(s["dq"], dtype=np.float32),
            projected_gravity=(rotation.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32),
        )
        local = np.concatenate(
            [
                values["dof_pos"],
                values["dof_vel"],
                values["projected_gravity"],
                values["base_ang_vel"],
                self.last_action,
                *[np.concatenate(self.history[k]) for k, _ in HISTORY],
            ]
        )
        z = np.asarray(source["z"], dtype=np.float32)
        observation = np.concatenate([local, z]).astype(np.float32)
        if (
            observation.shape != (721,)
            or not np.isfinite(observation).all()
            or not np.isclose(np.linalg.norm(z), 16, atol=1e-3)
        ):
            raise ValueError("Invalid Heading local/z observation")
        for key, _ in HISTORY:
            self.history[key].appendleft(values[key].copy())
        return observation, self.yaw_metrics()
