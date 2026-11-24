"""Approximate fixed-camera initialization from an initially upright person.

This is an opt-in monocular convention, not a measured gravity/floor estimator.
The camera remains fixed after initialization, including across track resets.
"""

import numpy as np
from scipy.spatial.transform import Rotation


class AutoFixedCalibration:
    sample_count = 15
    _yup_to_zup = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])

    def __init__(self):
        self.image_size = None
        self.focal = self.center = None
        self.rotation = self.translation = None
        self._samples = []
        self.ready = False

    def check_frame(self, rgb):
        height, width = rgb.shape[:2]
        if self.image_size is None:
            if min(width, height) <= 0:
                raise ValueError("TRAM auto-fixed requires nonempty RGB")
            self.image_size = (width, height)
            # Same fallback as the supplied ViMo TrackDataset.
            self.focal = np.float32(np.hypot(width, height))
            self.center = np.asarray([width / 2., height / 2.], dtype=np.float32)
        elif self.image_size != (width, height):
            raise ValueError("TRAM auto-fixed image_size changed; restart for the new camera grid")

    def rectify(self, rgb):
        self.check_frame(rgb)
        return rgb  # No lens distortion calibration is available.

    def reset(self):
        # Never re-level the world to a crouching/leaning person after track loss.
        if not self.ready:
            self._samples.clear()

    def observe(self, raw, world_pose, feet):
        if self.ready:
            return True
        pose = world_pose(raw, np.eye(3), np.zeros(3))
        up = self._yup_to_zup.T @ Rotation.from_quat(pose[3:7]).as_matrix()[:, 2]
        self._samples.append((up, {key: np.array(value, copy=True) for key, value in raw.items()}))
        if len(self._samples) < self.sample_count:
            return False
        up = np.mean([sample[0] for sample in self._samples], axis=0)
        norm = np.linalg.norm(up)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("TRAM auto-fixed cannot initialize from inconsistent upright poses")
        up /= norm
        # Preserve the camera's horizontal direction; only remove pitch/roll.
        right = np.array([1., 0., 0.])
        right -= (right @ up) * up
        if np.linalg.norm(right) < 1e-6:
            right = np.array([0., 0., 1.])
            right -= (right @ up) * up
        right /= np.linalg.norm(right)
        rotation = np.stack([right, up, np.cross(right, up)])
        soles = np.asarray([feet(sample[1], rotation, np.zeros(3)) for sample in self._samples])
        if soles.shape != (self.sample_count, 2) or not np.isfinite(soles).all():
            raise ValueError("TRAM auto-fixed requires finite left/right sole predictions")
        # Initial lower sole defines the floor; do not flatten later steps/jumps.
        self.rotation = rotation
        self.translation = np.array([0., -float(np.median(soles.min(axis=1))), 0.])
        self.ready = True
        self._samples.clear()
        return True

    def report(self):
        return dict(method="estimated_intrinsics_initial_upright_person", ready=self.ready,
                    initialization_samples=self.sample_count, image_size=self.image_size,
                    img_focal=None if self.focal is None else float(self.focal),
                    img_center=None if self.center is None else self.center.tolist(),
                    world_cam_R=None if self.rotation is None else self.rotation.tolist(),
                    world_cam_T=None if self.translation is None else self.translation.tolist())
