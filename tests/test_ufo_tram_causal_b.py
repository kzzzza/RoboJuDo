"""Check the causal B stream without opening a camera or loading model assets."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robojudo.video.tram_causal_b import CausalEncoder


class FrozenB:
    def __init__(self):
        self.default = np.zeros(29)
        self.encoder = self

    def reset(self):
        self.size = 0

    def _fk(self, pose):
        return SimpleNamespace(
            pose=pose,
            positions=np.tile(pose[:3], (31, 1)),
            rotations=np.tile(Rotation.from_quat(pose[3:7]).as_matrix(), (31, 1, 1)),
            yaw=np.deg2rad(3) * self.size,
        )

    def run(self, _outputs, inputs):
        self.inputs = inputs
        state = inputs["state"]
        z = np.zeros((1, 256), dtype=np.float32)
        z[0, :2] = [16, state[0, 29]]
        return [z * (16 / np.linalg.norm(z))]


def test_causal_b_uses_actual_intervals_and_emits_first_frame():
    kit = FrozenB()
    encoder = CausalEncoder(kit)
    first_pose = np.r_[0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 1.0, np.zeros(29)]
    first = encoder.push(first_pose, 0.0)
    assert first.frame == 0 and first.timestamp_s == 0.0
    assert kit.inputs["state"].shape == (1, 64) and kit.inputs["privileged_state"].shape == (1, 463)
    np.testing.assert_array_equal(kit.inputs["state"][0, 29:58], np.zeros(29))
    np.testing.assert_array_equal(kit.inputs["privileged_state"][0, -186:], np.zeros(186))

    # The reference sent to consumers must not alias the encoder's prior pose.
    first.pose[7] = 100.0
    second_pose = first_pose.copy()
    second_pose[7] = 0.15
    second = encoder.push(second_pose, 0.05)
    assert second.frame == 1 and second.timestamp_s == 0.05
    assert kit.inputs["state"][0, 29] == pytest.approx(3.0)
    assert second.yaw == pytest.approx(np.deg2rad(3))
    assert np.linalg.norm(second.z) == pytest.approx(16)
    with pytest.raises(ValueError, match="timestamps must increase"):
        encoder.push(second_pose, 0.05)

    encoder.reset()
    new_start = encoder.push(second_pose, 0.05)
    assert new_start.frame == 0 and new_start.yaw == 0
    assert kit.inputs["state"][0, 29] == 0
