"""Online gravity/floor calibration for a stationary camera, not moving-camera SLAM."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedCameraPose:
    rotation: np.ndarray
    translation: np.ndarray
    device_time_s: float
    gravity_updated: bool
    height_source: str
    floor_points: int


class FixedPoseEstimator:
    """Observe tilt/height; retain the calibrated horizontal origin and yaw gauge."""

    def __init__(self, rotation, translation):
        self.seed_rotation = np.array(rotation, dtype=np.float64, copy=True)
        self.translation = np.array(translation, dtype=np.float64, copy=True)
        if (self.seed_rotation.shape != (3, 3) or self.translation.shape != (3,)
            or not np.isfinite(self.translation).all()
            or not np.allclose(self.seed_rotation.T @ self.seed_rotation, np.eye(3), atol=2e-4)
            or not np.isclose(np.linalg.det(self.seed_rotation), 1., atol=2e-4)
            or self.translation[1] <= 0):
            raise ValueError("Online fixed-camera estimation requires valid initial extrinsics and positive height")
        self.seed_height = float(self.translation[1])
        self.up = self.seed_rotation[1].copy()
        self.last_time = None
        self.height_source = "initial_calibration"
        self.floor_candidate = None
        self.floor_streak = 0
        self.floor_time = None
        self.gravity_updates = self.floor_updates = 0

    def _floor(self, points):
        if points is None:
            return None, 0
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        h = -p @ self.up
        p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > .3) & (p[:, 2] < 6)
              & (np.abs(h - self.seed_height) < .12)]
        if len(p) < 200:
            return None, len(p)
        # Reject wall strips and tiny patches: a floor must span both axes.
        if np.any(np.ptp(np.percentile(p[:, [0, 2]], [5, 95], axis=0), axis=0) < .5):
            return None, len(p)
        for _ in range(3):
            center = np.median(p, axis=0)
            _, _, vh = np.linalg.svd(p - center, full_matrices=False)
            normal = vh[-1]
            residual = np.abs((p - center) @ normal)
            keep = residual < .02
            if keep.mean() < .7 or keep.sum() < 200:
                return None, len(p)
            p = p[keep]
        if abs(normal @ self.up) < np.cos(np.deg2rad(2)):
            return None, len(p)
        heights = -p @ self.up
        height = float(np.median(heights))
        if np.percentile(np.abs(heights - height), 95) > .015:
            return None, len(p)
        return height, len(p)

    def update(self, device_time_s, accelerations, gyros, points=None):
        t = float(device_time_s)
        if not np.isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("Non-increasing camera sensor timestamp")
        dt = 0. if self.last_time is None else t - self.last_time
        self.last_time = t
        acc, gyro = np.asarray(accelerations, dtype=np.float64), np.asarray(gyros, dtype=np.float64)
        stable = (acc.ndim == 2 and acc.shape[1:] == (3,) and len(acc) >= 20
                  and gyro.shape == acc.shape and np.isfinite(acc).all() and np.isfinite(gyro).all())
        if stable:
            measured = np.median(acc, axis=0)
            magnitude = np.linalg.norm(measured)
            stable = (abs(magnitude - 9.81) < .35
                      and np.percentile(np.linalg.norm(gyro, axis=1), 95) < .05
                      and np.max(np.std(acc, axis=0)) < .12)
            if stable:
                measured /= magnitude
                # This mode assumes a fixed camera. Large changes require recalibration.
                stable = measured @ self.seed_rotation[1] > np.cos(np.deg2rad(10))
            if stable:
                alpha = 1 - np.exp(-min(dt, .1) / 2.)
                self.up = (1 - alpha) * self.up + alpha * measured
                self.up /= np.linalg.norm(self.up)
                self.gravity_updates += 1
        floor_points = 0
        if not stable:
            self.floor_streak = 0
        if stable and points is not None:
            height, floor_points = self._floor(points)
            if height is None:
                self.floor_streak = 0
            else:
                consistent = self.floor_candidate is not None and abs(height - self.floor_candidate) < .025
                self.floor_streak = self.floor_streak + 1 if consistent else 1
                self.floor_candidate = height
                if self.floor_streak >= 3:
                    elapsed = .5 if self.floor_time is None else min(t - self.floor_time, 1.)
                    self.translation[1] += (1 - np.exp(-elapsed / 5.)) * (height - self.translation[1])
                    self.height_source = "depth_floor"
                    self.floor_updates += 1
                    self.floor_time = t
        # Minimal tilt correction retains the initial yaw rather than integrating gyro yaw.
        a, b = self.up, self.seed_rotation[1]
        v = np.cross(a, b)
        skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        correction = np.eye(3) + skew + skew @ skew / (1 + a @ b)
        rotation = self.seed_rotation @ correction
        translation = self.translation.copy()
        rotation.setflags(write=False)
        translation.setflags(write=False)
        return FixedCameraPose(rotation, translation, t, bool(stable), self.height_source, floor_points)
