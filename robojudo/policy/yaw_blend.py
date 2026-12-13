"""Optional blending of two directions in the frozen UFO latent space (50 Hz)."""

import math
import os

import numpy as np


def _smooth(value, low, high):
    u = min(1.0, max(0.0, (value - low) / (high - low)))
    return u * u * (3.0 - 2.0 * u)


def _wrapped_abs(angle):
    return abs(math.atan2(math.sin(angle), math.cos(angle)))


class YawBlend:
    """Use full C on reset, then reduce its contribution only near straight motion.

    The policy calls apply once per *control* tick. A held reference has zero
    increments. The decaying turn envelope bridges the 30 Hz reference gaps.
    """

    def __init__(self, mode="full"):
        if mode not in ("full", "mid", "adaptive"):
            raise ValueError("RGB_BFM_YAW must be full, mid or adaptive")
        self.mode = mode
        self.reset()

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("RGB_BFM_YAW", "full"))

    def reset(self):
        self.previous = None
        self.turn = 0.0
        self.strength = 1.0
        self.fallbacks = 0

    def apply(self, raw, corrected, command, estimate, trim):
        if self.mode == "full":
            return corrected
        if not all(map(math.isfinite, (command, estimate, trim))):
            raise ValueError("Nonfinite yaw")
        if self.mode == "mid":
            self.strength = 0.5
        else:
            if self.previous is not None:
                delta = _wrapped_abs(command - self.previous)
                self.turn = max(0.85 * self.turn, delta)
                error = _wrapped_abs(command - estimate - trim)
                demand = max(_smooth(math.degrees(error), 1.0, 5.0),
                             _smooth(math.degrees(self.turn), 0.25, 1.0))
                target = 0.5 + 0.5 * demand
                self.strength += min(0.125, max(-0.04, target - self.strength))
            self.previous = command

        if self.strength >= 1.0:
            return corrected
        mixed = (1.0 - self.strength) * raw + self.strength * corrected
        size = float(np.linalg.norm(mixed))
        if not math.isfinite(size):
            raise ValueError("Nonfinite mixed z")
        if size < 1e-5:
            self.fallbacks += 1
            self.strength = 1.0
            return corrected
        return mixed * (float(np.linalg.norm(raw)) / size)
