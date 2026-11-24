"""Verify per-frame Stage 2 correction and reset behavior."""

import numpy as np
import pytest

from robojudo.video.tram_causal_pose import CausalPose


class Feet:
    limits = np.tile([-2.0, 2.0], (29, 1))

    def __init__(self):
        self.solves = 0

    def sole_z(self, pose):
        return np.full(2, pose[2] - 0.8)

    def markers(self, pose):
        return pose[:3] + [[0.05, 0.1, -0.8], [0.05, -0.1, -0.8]]

    def solve(self, pose, target):
        self.solves += 1
        return pose[7:] + np.r_[0.8, np.zeros(28)]


def pose(x=0.0, sign=1.0):
    return np.r_[[x, 0.0, 0.8, 0.0, 0.0, 0.0, sign], np.zeros(29)]


def test_first_frame_alignment_and_previous_static_foot_lock():
    feet = Feet()
    stage = CausalPose(feet)
    probability = [0, 0.9, 0, 0.1, 0, 0]
    first = stage.push(pose(), 0.0, probability, [0.2, 0.4])
    assert first.shape == (36,) and first.dtype == np.float32
    assert first[2] == pytest.approx(0.8 + (1.15 * 0.2 + 0.35 * 0.4) / 1.5)
    second = stage.push(pose(x=0.1, sign=-1.0), 1 / 30, probability, [0.2, 0.4])
    np.testing.assert_allclose(second, first, atol=1e-6)
    assert feet.solves == 0

    stage.reset()
    new = stage.push(pose(x=0.1, sign=-1), 0.0, probability, [0.2, 0.4])
    assert new[0] == pytest.approx(0.1)
    assert new[6] == -1


def test_current_pose_with_bounded_ik_correction_and_timestamp_check():
    feet = Feet()
    stage = CausalPose(feet)
    probability = [0, 0.75, 0, 0.75, 0, 0]
    stage.push(pose(), 0.0, probability, [0.0, 0.0])
    second = stage.push(pose(x=0.1), 1 / 30, probability, [0.0, 0.0])
    assert second[0] == pytest.approx(0.1)
    assert second[7] == pytest.approx(0.18)
    assert feet.solves == 1
    with pytest.raises(ValueError, match="timestamps"):
        stage.push(pose(), 1 / 30, probability, [0.0, 0.0])
