"""Sensor-only interface to the external G1-H-v1 binary. No network or DDS.

Pass a release directory containing g1_h.json. Its keys are the ten filenames
in SHA256. Each value is an absolute path or a path relative to that directory.
Alternatively use a runtime-only g1_h.json with runtime and provenance keys.
The runtime object maps H.json, libg1filter.so and g1_29dof.xml to file paths.
The provenance object records the remaining source file digests.
Preserve the meshes directory next to g1_29dof.xml. The Python references are
checked as provenance only. No estimator project is imported or modified.
Requires the published Linux shared library and MuJoCo 3.8.1.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock
import weakref

import numpy as np


SHA256 = {
    "H.json": "aa72cbece26fefd7c74ea26a6f49c60a57b301177f615d6572dc6e7893dc0129",
    "libg1filter.so": "859c579f90583f8f1345144a3a0d37f6a257b86285decf2dd3a951b6251952f2",
    "g1_29dof.xml": "579c8d3d98afa207cc816f1f6bdbe2594c6153cd00d6cdf644a102a4794b5920",
    "kernel_g.py": "7a49bb5f8aea193ec46afbf861748799000bd5a1eab2e081da1de22b332b8337",
    "odometry_h.py": "877ce37a6890c6502b8be383376ab5c4d16d879ac6612d3a22ae72b539239491",
    "common.py": "ad5108d4c7c6dc1fcdea4d1aa21cae76a4b77ed5c5de88925e5980143cefed9e",
    "paths.py": "bcc0f80ec0ce3b559bb970390089a8201c34435743f04beab72da7d02381fa76",
    "surface.py": "5ad9b1a941bb348fbb68e4e66c3a231b9837f3ed47033c84630b3db486481e9f",
    "lafan.py": "2f6becf0561ec5e76b6fbf0911712927a546ec9e662ec4ea54ff20d64dac0f2a",
    "replay.py": "bc71ae02c4bc79288ddcaf6bea2d4e0c951cfb503efe4ee11ec261f7ad2ec2cc",
}


def _release(root):
    root = Path(root).resolve(strict=True)
    manifest = json.loads((root / "g1_h.json").read_text(encoding="utf-8"))
    expected = set(SHA256)
    if isinstance(manifest, dict) and set(manifest)=={'runtime','provenance'}:
        expected = {'H.json','libg1filter.so','g1_29dof.xml'}
        if manifest['provenance'] != {k:v for k,v in SHA256.items() if k not in expected}:
            raise ValueError('External source provenance mismatch')
        manifest=manifest['runtime']
    if not isinstance(manifest, dict) or set(manifest) != expected:
        raise ValueError("Expected the G1-H-v1 release manifest")
    files = {}
    for name in sorted(expected):
        digest=SHA256[name]
        path = (root / manifest[name]).resolve(strict=True)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"G1-H-v1 digest mismatch: {name}")
        files[name] = path
    cfg = json.loads(files["H.json"].read_text(encoding="utf-8"))
    if (cfg["version"], cfg["hz"], cfg["sha256"]) != ("G1-H-v1", 200, SHA256["libg1filter.so"]):
        raise ValueError("Inconsistent release metadata")
    return files, _array(cfg["parameters"], (12,))


def _array(values, shape):
    x = np.asarray(values, dtype=np.float64, order="C")
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite values of shape {shape}")
    return x


@lru_cache(maxsize=1)
def _runtime(xml, binary):
    """Bind the published C ABI using an isolated, read-only FK model."""
    import mujoco as mj

    if mj.__version__ != "3.8.1":
        raise RuntimeError("G1-H-v1 requires MuJoCo 3.8.1")
    lib = ct.CDLL(str(binary))
    lib.mj_version.restype = ct.c_int
    if lib.mj_version() != mj.mj_version():
        raise RuntimeError("MuJoCo ABI mismatch")
    lib.initg.argtypes, lib.initg.restype = [ct.c_void_p] * 8, ct.c_void_p
    lib.rung.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 4
    lib.rung.restype = ct.c_int
    lib.freeg.argtypes, lib.freeg.restype = [ct.c_void_p], None

    m = mj.MjModel.from_xml_path(str(xml))
    site = m.site("imu_in_pelvis")
    arm = np.array(site.pos, np.float64)
    if ((m.nbody, m.nq, m.nv) != (31, 36, 35) or m.site_bodyid[site.id] != m.body("pelvis").id
            or not np.array_equal(site.quat, [1., 0., 0., 0.])
            or not np.allclose(arm, [.04525, 0., -.08339], rtol=0., atol=1e-9)):
        raise ValueError("Unexpected pelvis IMU or G1 dimensions")

    # ABI geometry consists of 64 sphere centres in 18 body-local frames.
    # Each capsule contributes its two end points, in negative/positive Z order.
    points, radii, owners = [], [], []
    rotation = np.empty(9)
    for i in range(m.ngeom):
        body = int(m.geom_bodyid[i])
        if not body or not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
            mj.mju_quat2Mat(rotation, m.geom_quat[i])
            delta = rotation[2::3] * m.geom_size[i, 1]
            ends = (m.geom_pos[i] - delta, m.geom_pos[i] + delta)
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
            ends = (m.geom_pos[i],)
        else:
            continue
        for point in ends:
            points.append(point)
            radii.append(m.geom_size[i, 0])
            owners.append(body)
    bodies, starts, counts = np.unique(owners, return_index=True, return_counts=True)
    if (len(points) != 64 or len(bodies) != 18 or starts[-1] != 62 or counts.max() > 16
            or not np.array_equal(owners, np.repeat(bodies, counts))
            or [m.body(int(bodies[j])).name for j in (4, 8)] != [
                "left_ankle_roll_link", "right_ankle_roll_link"]):
        raise ValueError("Geometry incompatible with G1-H-v1")
    spec = (bodies.astype(np.int32), starts.astype(np.int32), _array(points, (64, 3)),
            _array(radii, (64,)), arm)
    return m, lib, spec


def _pelvis(p, v, R, R0, omega, arm):
    return p - (R - R0) @ arm, v - R @ np.cross(omega, arm)


class G1H:
    """One stationary startup and one uninterrupted stream per instance.

    R0 rotates pelvis IMU vectors into the startup frame. Align the frame once.
    Feed one raw simultaneous measurement every 5 ms, before lever-arm removal.
    p is the pelvis displacement relative to startup, not an absolute position.
    v and R are expressed in the same frame. Do not feed invalid outputs to a
    controller. A stream error requires fresh calibration and a new instance.
    """

    def __init__(self, release, joint_names, R0):
        import mujoco as mj

        raw = _array(R0, (3, 3))
        if np.linalg.norm(raw.T @ raw - np.eye(3)) > 1e-5 or np.linalg.det(raw) <= 0:
            raise ValueError("Invalid initial rotation")
        u, _, vt = np.linalg.svd(raw)
        self._R0 = np.ascontiguousarray(u @ vt)
        files, cfg = _release(release)
        m, lib, spec = _runtime(files["g1_29dof.xml"], files["libg1filter.so"])
        self._model, self._data, self._lib = m, mj.MjData(m), lib
        self._arm = spec[-1].copy()
        names = tuple(joint_names)
        canonical = tuple(m.joint(i).name for i in range(1, 30))
        if len(names) != 29 or set(names) != set(canonical):
            raise ValueError("Expected all 29 G1 joint names exactly once")
        self._order = np.array([names.index(name) for name in canonical])
        inputs = (self._R0, np.zeros(3), *spec, cfg)
        self._handle = lib.initg(*(a.ctypes.data for a in inputs))
        if not self._handle:
            raise RuntimeError("G1-H-v1 initialization failed")
        self._free = weakref.finalize(self, lib.freeg, self._handle)
        self._lock = RLock()
        self._last = None
        self._supported = False

    def close(self):
        with self._lock:
            self._free()

    def step(self, t, q, dq, gyro, force):
        """Measurement time in seconds, radians, rad/s, rad/s and m/s²."""
        with self._lock:
            return self._step(t, q, dq, gyro, force)

    def _step(self, t, q, dq, gyro, force):
        if not self._free.alive:
            raise RuntimeError("Closed H stream. Recalibrate and construct a new G1H")
        try:
            if np.ndim(t) != 0 or not np.isfinite(t):
                raise ValueError("Expected one finite measurement timestamp")
            t = float(t)
            if self._last is not None and abs((t - self._last) - .005) > 1.e-5:
                raise ValueError("Expected an uninterrupted 200 Hz stream")
            gyro = _array(gyro, (3,))
            x = np.empty(64, np.float32)
            with np.errstate(over="raise", invalid="raise"):
                x[:3], x[3:6] = gyro, _array(force, (3,))
                x[6:35] = _array(q, (29,))[self._order]
                x[35:] = _array(dq, (29,))[self._order]
            out = np.empty(26, np.float64)
            rc = self._lib.rung(self._handle, self._model._address, self._data._address,
                                1, x.ctypes.data, None, out.ctypes.data, None)
            if rc or not np.isfinite(out).all():
                raise FloatingPointError("Invalid G1-H-v1 output")
            self._last = t
            status, lost = int(out[21]), int(out[23])
            if status not in (0, 1, 2) or lost < 0:
                raise ValueError("Unexpected G1-H-v1 support diagnostics")
            if status == 1:
                self._supported = True
            elif status == 2 or lost > 10:
                self._supported = False
            R = out[6:15].reshape(3, 3).copy()
            out[2] += out[25]  # Published floor offset, once only.
            p, v = _pelvis(out[:3], out[3:6], R, self._R0, gyro - out[15:18], self._arm)
            if not (np.isfinite(p).all() and np.isfinite(v).all()):
                raise FloatingPointError("Invalid converted pelvis estimate")
            return dict(p=p, v=v, R=R, valid=self._supported, status=status, lost=lost)
        except Exception:
            self.close()
            raise
