"""Latest-frame TRAM Stage 2 sole alignment and G1 static-foot correction.

Retain the kit's height alignment, foot targets, and joint correction limits.
The centered pose filter and centered IK average need future frames, so this
streaming path instead corrects the current pose and rate-limits the IK delta.
"""

import numpy as np


class CausalPose:
    """One output for every input using the supplied G1 feet geometry."""

    def __init__(self, geometry, fps=30.0):
        if not np.isfinite(fps) or not 1 <= fps <= 240:
            raise ValueError("Expected video frame rate in [1, 240]")
        self.geometry = geometry
        self.lower, self.upper = np.asarray(geometry.limits, dtype=np.float64).T
        self.delta_limit = 0.18 * 30 / fps
        self.reset()

    def reset(self):
        self._timestamp = None
        self._quaternion = None
        self._foot = None
        self._probability = None
        self._target = None
        self._delta = None
        self._correction = np.zeros(3)

    def push(self, pose36, timestamp_s, static_prob6, human_sole_z):
        """Correct the current world Z-up, xyzw G1 pose with same-frame predictions."""
        pose = np.array(pose36, dtype=np.float64, copy=True)
        probability = np.asarray(static_prob6, dtype=np.float64)
        human = np.asarray(human_sole_z, dtype=np.float64)
        timestamp = float(timestamp_s)
        if not np.isfinite(timestamp) or (self._timestamp is not None and timestamp <= self._timestamp):
            raise ValueError("Expected strictly increasing TRAM frame timestamps")
        if pose.shape != (36,) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite G1 pose36")
        quat = pose[3:7]
        norm = np.linalg.norm(quat)
        if abs(norm - 1) > 0.001:
            raise ValueError("Expected a unit xyzw root quaternion")
        if (
            probability.shape != (6,)
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
        ):
            raise ValueError("Expected six finite static probabilities in [0, 1]")
        if human.shape != (2,) or not np.isfinite(human).all():
            raise ValueError("Expected two finite human sole heights in metres")

        quat /= norm
        if self._quaternion is not None and self._quaternion @ quat < 0:
            quat *= -1

        probability = probability[[1, 3]]
        residual = human - self.geometry.sole_z(pose)
        if not np.isfinite(residual).all() or np.abs(residual).max() > 3:
            raise ValueError("Human and G1 sole heights disagree; verify units and camera calibration")
        pose[2] += np.average(residual, weights=0.25 + probability)

        foot = self.geometry.markers(pose)
        correction = self._correction.copy()
        if self._probability is not None:
            active = self._probability > 0.8
            if active.any():
                correction[:2] += (foot - self._foot)[active, :2].mean(0)
        pose[:3] -= correction
        corrected_foot = foot - correction
        if self._target is None:
            target = corrected_foot
        else:
            weights = self._probability[:, None]
            target = weights * self._target + (1 - weights) * corrected_foot

        # The batch solver's 1 mm tolerance also avoids a CCD sweep when the
        # current target already matches both markers, including the first frame.
        if np.max(np.sum((target - corrected_foot) ** 2, axis=1)) > 1e-6:
            delta = self.geometry.solve(pose, target) - pose[7:]
        else:
            delta = np.zeros(29)
        if self._delta is not None:
            delta = self._delta + np.clip(delta - self._delta, -self.delta_limit, self.delta_limit)
        pose[7:] = np.clip(pose[7:] + delta, self.lower, self.upper)

        self._timestamp = timestamp
        self._quaternion = quat.copy()
        self._foot = foot
        self._probability = probability
        self._target = target
        self._delta = delta
        self._correction = correction
        return pose.astype(np.float32)
