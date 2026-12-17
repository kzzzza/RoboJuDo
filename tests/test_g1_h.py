"""Regression for the optional G1-H-v1 reader.

Run this file with --release <folder> to include binary integration checks.
The basic unit tests have no dependency on a state estimation checkout.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

# Load just the reader so the hardware, DDS and visualization stack stay offline.
PATH = Path(__file__).resolve().parents[1] / "robojudo" / "estimation" / "g1_h.py"
SPEC = importlib.util.spec_from_file_location("g1_h", PATH)
h = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(h)
RELEASE = None
I = np.eye(3)
Q = np.zeros(29)
G = np.zeros(3)
A = np.array([0., 0., 9.81])


class Contracts(unittest.TestCase):
    def test_lever_arm(self):
        arm = np.array([.04525, 0., -.08339])
        R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        p, v = h._pelvis(np.array([-.04525, .04525, 0.]), np.array([-.0905, 0., 0.]),
                         R, I, np.array([0., 0., 2.]), arm)
        np.testing.assert_allclose(p, 0., atol=1.e-12)
        np.testing.assert_allclose(v, 0., atol=1.e-12)

    def test_manifest_required(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "g1_h.json"
            p.write_text("{}")
            with self.assertRaises(ValueError):
                h._release(temp)
            p.write_text(json.dumps({name: p.name for name in h.SHA256}))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                h._release(temp)


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if RELEASE is None:
            raise unittest.SkipTest("Provide --release for G1-H-v1 binary checks")
        paths, _ = h._release(RELEASE)
        m, _, _ = h._runtime(paths["g1_29dof.xml"], paths["libg1filter.so"])
        cls.names = tuple(m.joint(i).name for i in range(1, 30))

    def test_order_and_static(self):
        a = h.G1H(RELEASE, self.names, I)
        b = h.G1H(RELEASE, self.names[::-1], I)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        for i in range(200):
            q = np.arange(29) * (.001 * np.sin(i / 20))
            dq = np.arange(29) * (.01 * np.cos(i / 20))
            x = a.step(i / 200, q, dq, G, A)
            y = b.step(i / 200, q[::-1], dq[::-1], G, A)
            self.assertEqual(set(x), {"p", "v", "R", "status", "valid", "lost"})
            for k in x:
                np.testing.assert_array_equal(x[k], y[k])
            if i == 0:
                self.assertFalse(x["valid"])
        self.assertTrue(x["valid"])

    def test_bad_initialization(self):
        for R in (-I, I * 2, I * np.nan, I[1:]):
            with self.assertRaises(ValueError):
                h.G1H(RELEASE, self.names, R)
        with self.assertRaises(ValueError):
            h.G1H(RELEASE, self.names[:1] * 29, I)

    def test_fault_latches(self):
        samples = [(t, Q, Q, G, A) for t in (0., .01, -.005, np.nan, .0051)]
        samples.extend([(.005, Q[:-1], Q, G, A), (.005, Q, Q, G, A * np.nan),
                        (.005, Q, Q, [0., 0., np.inf], A), (.005, Q, Q, G, A * 1.e50)])
        for packet in samples:
            a = h.G1H(RELEASE, self.names, I)
            a.step(0., Q, Q, G, A)
            with self.assertRaises((ValueError, FloatingPointError)):
                a.step(*packet)
            with self.assertRaises(RuntimeError):
                a.step(.005, Q, Q, G, A)
            a.close()


def compare_release(release, oracle, packets, R0):
    """Optional external SDK audit. No absolute position or truth velocity input."""
    from time import perf_counter_ns

    a = h.G1H(release, tuple(oracle.kernel.fk.model.joint(i).name for i in range(1, 30)), R0)
    (p, v, rotation), raw = oracle.batch(packets)
    arm = oracle.kernel.fk.origin
    estimate = {
        "p": p - (rotation - R0) @ arm,
        "v": v - np.einsum("nij,nj->ni", rotation, np.cross(packets[:, :3] - raw[:, 15:18], arm)),
        "R": rotation,
    }
    peak = {name: 0. for name in estimate}
    supported = False
    nvalid = 0
    times = []
    for i, packet in enumerate(packets):
        start = perf_counter_ns()
        row = a.step(i / 200., packet[6:35], packet[35:], packet[:3], packet[3:6])
        times.append((perf_counter_ns() - start) * 1.e-6)
        status, lost = int(raw[i, 21]), int(raw[i, 23])
        supported = status == 1 or (supported and status == 0 and lost <= 10)
        if (row["valid"], row["status"], row["lost"]) != (supported, status, lost):
            raise AssertionError(f"Support mismatch at {i}")
        nvalid += int(supported)
        for name, values in estimate.items():
            peak[name] = max(peak[name], float(np.abs(row[name] - values[i]).max()))
    a.close()
    if not times or max(peak.values()) >= 1.e-9:
        raise AssertionError(peak)
    return dict(frames=len(times), valid=nvalid, max_error=peak,
                p99_ms=float(np.percentile(times, 99)), over_5ms=int(sum(t > 5. for t in times)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path)
    args, tail = parser.parse_known_args()
    RELEASE = args.release
    if RELEASE is not None:
        import sys
        sys.path.insert(0, str(PATH.parents[2] / "scripts"))
        from setup_ufo_tasks import use_task_mujoco
        use_task_mujoco(require_h=True)
    unittest.main(argv=[__file__, *tail], verbosity=2)
