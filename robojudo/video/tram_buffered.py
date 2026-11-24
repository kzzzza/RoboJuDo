"""Experimental, simulation-only adapter for the supplier's full lookahead filters.

Irregular camera predictions are interpolated on their real time axis to 30 Hz.
The unmodified supplier then applies centered Stage 2, 50 Hz resampling and B's
future velocity/z averaging. No source timestamp is replaced by output time.
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .tram_assets import resolve_tram_b_model, verify_tram
from .tram_worker import TramVisionWorker


class BufferedTramPose:
    def __init__(self, root, b_model=None):
        root = verify_tram(root)
        sys.path.insert(0, str(root))
        from bridge import G1CommandStream, TrackedPoseResampler
        from online_static import FixedLagStatic

        self.stage = FixedLagStatic(
            fps=30.0,
            robot_xml=root / "teacher/run_snapshot/assets/robot/g1_mocap_29dof.xml",
            mesh_dir=root / "control/robot/meshes",
        )
        self.resampler = TrackedPoseResampler()
        self.encoder = G1CommandStream(root / "control", b_model=resolve_tram_b_model(b_model))
        self.previous = None
        self.tick = 0
        self.origin = None

    def _push_uniform(self, pose, timestamp, probability, soles):
        commands = []
        for t, corrected in self.stage.push(pose, timestamp, probability, soles):
            for sample_t, sample in self.resampler.push(corrected, t):
                command = self.encoder.push(sample, sample_t)
                if command is not None:
                    commands.append(command)
        return commands

    def push(self, pose, timestamp, probability, soles):
        pose = np.asarray(pose, dtype=np.float64)
        probability = np.asarray(probability, dtype=np.float64)
        soles = np.asarray(soles, dtype=np.float64)
        timestamp = float(timestamp)
        if (
            pose.shape != (36,)
            or probability.shape != (6,)
            or soles.shape != (2,)
            or not np.isfinite(np.r_[pose, probability, soles, timestamp]).all()
            or abs(np.linalg.norm(pose[3:7]) - 1) > 0.001
        ):
            raise ValueError("Invalid simultaneous TRAM pose/probabilities/soles")
        current = (timestamp, pose.copy(), probability.copy(), soles.copy())
        if self.previous is None:
            self.previous, self.origin, self.tick = current, timestamp, 1
            return self._push_uniform(pose, timestamp, probability, soles)
        old_t, old, old_prob, old_soles = self.previous
        gap = timestamp - old_t
        if not 0 < gap <= 2.0:
            raise ValueError("TRAM buffered input discontinuity; reset the track")
        rotation = Rotation.from_quat(old[3:7])
        delta = (rotation.inv() * Rotation.from_quat(pose[3:7])).as_rotvec()
        commands = []
        while self.origin + self.tick / 30 <= timestamp + 1e-9:
            sample_t = self.origin + self.tick / 30
            fraction = np.clip((sample_t - old_t) / gap, 0, 1)
            sample = old + fraction * (pose - old)
            sample[3:7] = (rotation * Rotation.from_rotvec(fraction * delta)).as_quat()
            commands.extend(
                self._push_uniform(
                    sample,
                    sample_t,
                    old_prob + fraction * (probability - old_prob),
                    old_soles + fraction * (soles - old_soles),
                )
            )
            self.tick += 1
        self.previous = current
        return commands


class BufferedTramWorker(TramVisionWorker):
    """Used only by the dedicated sim experiment, never the real launcher."""

    def __init__(self, root, calibration, b_model, device, **kwargs):
        super().__init__(root, calibration, b_model, device, **kwargs)
        self.buffer_root, self.buffer_b = root, b_model
        self.buffered = BufferedTramPose(root, b_model)
        self.pending = []
        print(
            "TRAM SIM override: supplier centered root=21/joints=17, IK mean=5, future z mean=8; "
            "30 Hz pose / 50 Hz B, original capture timestamps retained",
            flush=True,
        )

    def reset(self):
        super().reset()
        self.buffered = BufferedTramPose(self.buffer_root, self.buffer_b)
        self.pending.clear()

    def encode_pose(self, pose, timestamp, probability, soles):
        self.pending.extend(self.buffered.push(pose, timestamp, probability, soles))
        return None
