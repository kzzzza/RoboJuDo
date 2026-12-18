"""Trusted, external State Estimate MT release. No estimator training code or DDS."""

import hashlib
import importlib.util
import json
from multiprocessing.connection import Connection
from pathlib import Path
import sys

import numpy as np


# Check metadata *before* importing either Python entry point or loading the SO.
RELEASES = {
    "fc0b139ae846a242fea40d9a0dac564d4885bab7d37583106eafac719719eed1": "mt2-precise-linux-x86_64",
    "0fb4cdf2c677db8d4d84c37e4331b1c72c8ab00f83e6e04f1f77c430395f55b3": "mt2-precise-s4",
}
ARM = np.array([.04525, 0., -.08339])


def _load(root, name):
    spec = importlib.util.spec_from_file_location("_g1_mt_" + name, root / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Run the verified source, never a stale .pyc left in the bundle.
    exec(compile((root / (name + ".py")).read_bytes(), spec.origin, "exec"), module.__dict__)
    return module


def verify(root):
    manifest = (root / "interface.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if digest not in RELEASES:
        raise ValueError("Unrecognized MT release (interface.json SHA-256)")
    for name, expected in json.loads(manifest)["files"].items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"MT checksum mismatch: {name}")
    return RELEASES[digest]


class MT:
    """One confirmed rest and one contiguous stream. All results are startup-relative."""

    def __init__(self, release, names):
        root = Path(release).expanduser().resolve()
        self.version = verify(root)
        self.model = _load(root, "inference").Model(root)
        self.rest = _load(root, "startup").Rest
        names = tuple(names)
        if len(names) != 29 or set(names) != set(self.model.joints):
            raise ValueError("Expected all MT joint names exactly once")
        self.order = np.array([names.index(n) for n in self.model.joints])
        # The deployed G1 AHRS uses the pelvis-aligned site. Reject another mount.
        m = self.model.fk
        site = m.site("imu_in_pelvis")
        if (site.bodyid[0] != m.body("pelvis").id or
                not np.allclose(site.pos, ARM, atol=1e-7, rtol=0.) or
                not np.allclose(site.quat, [1., 0., 0., 0.], atol=1e-7, rtol=0.) or
                not np.allclose(self.model.arrays[4].ravel(), ARM, atol=1e-7, rtol=0.)):
            raise ValueError("MT pelvis IMU extrinsics differ from the G1 AHRS")
        self.stream = None

    def preflight(self):
        # Exercise native FK, contact and filter instructions before SDK handoff.
        # This stream never enters control. No rest calibration is assumed here.
        probe = self.model.open(np.eye(3), np.zeros(3))
        x = np.zeros(64, np.float32)
        x[5] = 9.81
        for i in range(32):
            p, v, r, bias, status = probe.step(i * .005, x)
            if not np.isfinite(np.r_[p, v, r.ravel(), bias]).all() or status not in (0, 1, 2):
                raise ValueError("Invalid MT native preflight result")
        if status != 1:
            raise ValueError("MT failed stationary contact preflight")

    def start(self, rotation, stationary):
        self.stream = None
        rest = self.rest.measure(stationary, confirmed=True)
        self.r0 = np.asarray(rotation, dtype=np.float64).copy()
        self.stream = self.model.open(self.r0, np.zeros(3), rest)
        self.support = False
        self.lost = 0

    def step(self, row):
        if self.stream is None:
            raise ValueError("MT requires stationary calibration")
        try:
            return self._step(row)
        except Exception:
            self.stream = None
            raise

    def _step(self, row):
        if row.shape != (65,) or not np.isfinite(row).all():
            raise ValueError("Invalid MT observation")
        raw = row[1:7]
        # Raw simultaneous IMU samples: correction and bias are internal to MT.
        x = np.concatenate((raw, row[7:36][self.order], row[36:][self.order])).astype(np.float32)
        p, v, rotation, bias, status = self.stream.step(float(row[0]), x)
        if (status not in (0, 1, 2) or not np.isfinite(np.r_[p, v, rotation.ravel(), bias]).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0.)
                or np.linalg.det(rotation) <= 0.):
            raise ValueError("Invalid MT posterior")
        # 0 = propagation, 1 = regular contact, 2 = velocity reacquisition.
        # Brief propagation is allowed only after sustained operation has started.
        self.lost = self.lost + 1 if status == 0 else 0
        if status == 1:
            self.support = True
        elif self.lost > 10:
            self.support = False
        pelvis = p - (rotation - self.r0) @ ARM
        velocity = v - rotation @ np.cross(raw[:3] - bias, ARM)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        return np.array([self.support, status, self.lost, *pelvis[:2], *velocity[:2], yaw], dtype=np.float64)


def worker(link, release, names):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from setup_ufo_tasks import use_task_mujoco

    use_task_mujoco(require_h=True)
    estimator = MT(release, names)
    estimator.preflight()
    link.send_bytes(b"ready")
    while True:
        try:
            row = np.frombuffer(link.recv_bytes(8 * (9 + 600 * 3)), dtype=np.float64)
        except EOFError:
            return
        if row.size == 9 + 600 * 3:
            estimator.start(row[:9].reshape(3, 3), row[9:].reshape(600, 3))
            out = np.array([0., -1., 0., 0., 0., 0., 0., 0.])
        else:
            out = estimator.step(row)
        link.send_bytes(b"+" + out.tobytes())


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            worker(channel, sys.argv[2], sys.argv[3:])
        except Exception as error:
            channel.send_bytes(b"!" + f"MT: {error}".encode()[:2000])
