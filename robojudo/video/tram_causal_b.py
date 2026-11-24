"""Past-only UFO B encoding of a calibrated TRAM G1 pose stream."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# Keep the shipped derivative filter's sigma and radius on the available side.
_VELOCITY_WEIGHTS = np.exp(-0.5 * (np.arange(9) / 2.0) ** 2)


@dataclass(frozen=True)
class Command:
    frame: int
    timestamp_s: float
    pose: np.ndarray
    z: np.ndarray
    yaw: float


class CausalEncoder:
    """Reuse the verified kit's FK and B session without waiting for a future pose.

    Each input yields its own command. Backward differences use the source
    timestamps, and body velocities only use completed intervals. The initial
    pose uses zero velocities. B's current z is emitted without lookahead averaging.
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self._velocities = deque(maxlen=len(_VELOCITY_WEIGHTS))
        self.reset()

    def reset(self):
        self.encoder.reset()
        self._previous = None
        self._previous_time = None
        self._velocities.clear()

    def push(self, pose36, timestamp_s):
        pose = np.asarray(pose36, dtype=np.float64)
        timestamp_s = float(timestamp_s)
        if pose.shape != (36,) or not np.isfinite(pose).all() or not np.isfinite(timestamp_s):
            raise ValueError("Expected finite TRAM pose36 and source timestamp")
        norm = np.linalg.norm(pose[3:7])
        if abs(norm - 1.0) > 1e-3:
            raise ValueError("TRAM root xyzw quaternion must be normalized")
        if self._previous_time is not None and timestamp_s <= self._previous_time:
            raise ValueError("TRAM source timestamps must increase within a continuous track")
        pose = pose.copy()
        pose[3:7] /= norm

        # The archive's FK resolves joint names and unwraps heading against the
        # preceding pose. `size` is the number of poses already accepted.
        geometry = self.encoder._fk(pose)
        dof = pose[7:]
        if self._previous is None:
            linear = angular = np.zeros_like(geometry.positions)
            dq = np.zeros_like(dof)
        else:
            dt = timestamp_s - self._previous_time
            linear = (geometry.positions - self._previous.positions) / dt
            delta = geometry.rotations @ self._previous.rotations.transpose(0, 2, 1)
            angular = Rotation.from_matrix(delta).as_rotvec() / dt
            dq = (dof - self._previous.pose[7:]) / dt
        self._velocities.appendleft(np.stack((linear, angular)))
        weights = _VELOCITY_WEIGHTS[: len(self._velocities)]
        linear, angular = np.average(np.asarray(self._velocities), weights=weights, axis=0)

        # Same column packing, coordinate conventions and dimensions as the
        # original bridge. Only the temporal derivative/smoothing has changed.
        root = geometry.rotations[0]
        inv_heading = Rotation.from_euler("z", -np.arctan2(root[1, 0], root[0, 0])).as_matrix()
        local_rot = inv_heading @ geometry.rotations
        positions = geometry.positions
        state = np.r_[dof - self.encoder.default, dq, root.T @ [0.0, 0.0, -1.0], (root.T @ angular[0]) * 0.25]
        privileged = np.r_[
            positions[0, 2],
            ((positions[1:] - positions[0]) @ inv_heading.T).ravel(),
            np.concatenate((local_rot[:, :, 0], local_rot[:, :, 2]), axis=1).ravel(),
            (linear @ inv_heading.T).ravel(),
            (angular @ inv_heading.T).ravel(),
        ]
        state = state[None].astype(np.float32)
        privileged = privileged[None].astype(np.float32)
        if not np.isfinite(state).all() or not np.isfinite(privileged).all():
            raise ValueError("Non-finite causal UFO B features")
        z = np.asarray(self.encoder.encoder.run(None, {"state": state, "privileged_state": privileged})[0][0])
        norm = np.linalg.norm(z)
        if z.shape != (256,) or not np.isfinite(z).all() or abs(norm - 16) > 0.01:
            raise RuntimeError("Invalid causal UFO B embedding")

        frame = self.encoder.size
        self.encoder.size += 1
        self._previous = geometry
        self._previous_time = timestamp_s
        return Command(frame, timestamp_s, pose.copy(), z * np.float32(16 / norm), float(geometry.yaw))
