"""S4 offline integration. Use --release and optionally --recording execution.npz.

The standalone runner loads sensor modules only, without DDS or a viewer.
"""

import argparse
from pathlib import Path
import sys
import time
from types import ModuleType
import unittest
from xml.etree import ElementTree

import numpy as np


if __name__ in ("__main__", "__mp_main__"):
    root = Path(__file__).resolve().parents[1]
    for name in ("robojudo", "robojudo.environment", "robojudo.environment.utils", "robojudo.video"):
        module = ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = module

from robojudo.estimation.ahrs_sensor import EstimatorProcess, EstimatorFault, SensorSample, SensorEngine
from robojudo.estimation.sensor_stream import SensorResampler

RELEASE = RECORDING = None


def sample(t, q, force=None):
    return SensorSample(t, time.monotonic(), q, np.zeros(29), np.zeros(3),
                        np.array([0., 0., 9.81]) if force is None else force)


def transact(process, row):
    process.submit(row)
    deadline = time.monotonic() + 0.2
    while time.monotonic() < deadline:
        estimate = process.latest()
        if estimate and abs(estimate["timestamp"] - row.timestamp) < 1e-7:
            return estimate
        time.sleep(.0001)
    raise TimeoutError("missing snapshot")


class Feedback(unittest.TestCase):
    def start(self, **kwargs):
        process = EstimatorProcess(**kwargs)
        self.addCleanup(process.close)
        return process

    def test_default(self):
        process = self.start()
        self.assertNotIn("h_valid", transact(process, sample(0., np.zeros(29))))
        with self.assertRaises(EstimatorFault):
            EstimatorProcess(h_release="unused", joint_names=["bad"] * 29)

    def test_calibration_and_faults(self):
        if RELEASE is None:
            self.skipTest("pass --release to exercise H")
        names = [j.attrib["name"] for j in ElementTree.parse(RELEASE / "g1_29dof.xml")
                 .findall(".//worldbody//joint") if "name" in j.attrib]
        process = self.start(h_release=RELEASE, joint_names=names[::-1])
        q = np.zeros(29)
        force = None
        if RECORDING:
            # Recreate only the fixture's 1 s of virtual stationary packets,
            # exactly as EditingLoop.calibrate does for a tilted start.
            from scipy.spatial.transform import Rotation
            with np.load(RECORDING, allow_pickle=False) as f:
                initial = f["initial"]
            q = initial[7:][::-1]
            direction = Rotation.from_quat(initial[[4, 5, 6, 3]]).as_matrix()
            force = direction.T @ [0., 0., 9.81]
        process.calibrate()
        time.sleep(.01)
        for i in range(-199, 1):
            s = transact(process, sample(i * .005, q, force))
            self.assertEqual(s["h_valid"], i == 0)
        self.assertIsNotNone(s["h_xy"])
        if __name__ == "__main__":
            self.assertNotIn("mujoco", sys.modules)
        if RECORDING:
            self.replay(process, q, force, direction @ s["R"].T, initial[:3])
        stale = lambda: process.latest()["received_at"] + .05
        self.assertIsNone(process.latest(clock=stale)["h_xy"])
        with self.assertRaises(EstimatorFault):
            process.latest(require_fresh=True, clock=stale)
        epoch = process.calibrate()
        self.assertIsNone(process.latest()["h_xy"])
        stamp = process.latest()["timestamp"]
        time.sleep(.01)
        for i in range(1, 201):
            s = transact(process, sample(stamp + i * .005, q))
            self.assertEqual(s["epoch"], epoch)
            self.assertEqual(s["h_valid"], i == 200)
        np.testing.assert_allclose(s["h_xy"], 0., atol=1.e-5)
        with self.assertRaises(EstimatorFault):
            transact(process, sample(s["timestamp"] + .01, q))
        with self.assertRaises(EstimatorFault):
            process.latest()

    def replay(self, process, q, force, origin, start):
        engine, resampler = SensorEngine(), SensorResampler((200,))
        engine.calibrate()
        for i in range(-199, 1):
            engine.step(resampler.push(sample(i * .005, q, force))[0])
        with np.load(RECORDING, allow_pickle=False) as f:
            # Read only raw sensor packets for inference. Offline H outputs are
            # comparison targets. Undo the offline logger's startup-to-world transform.
            rows, valid = f["sensors"], f["h_valid"]
            inverse = np.linalg.inv(origin).T
            xy = ((f["estimate"] - start) @ inverse)[:, :2]
            vxy = (f["velocity"] @ inverse)[:, :2]
        peak, usable = 0., 0
        for i, row in enumerate(rows):
            packet = SensorSample(row[0], time.monotonic(), row[7:36][::-1], row[36:][::-1],
                                  row[1:4], row[4:7])
            s = transact(process, packet)
            ref = engine.step(resampler.push(packet)[0])
            for key in ("R", "omega", "force", "q", "dq"):
                np.testing.assert_array_equal(s[key], ref[key])
            self.assertEqual(s["h_valid"], valid[i])
            if not valid[i]:
                self.assertIsNone(s["h_xy"])
                self.assertIsNone(s["h_vxy"])
                continue
            usable += 1
            if i % 4 == 3:
                k = i // 4
                peak = max(peak, np.abs(s["h_xy"] - xy[k]).max(), np.abs(s["h_vxy"] - vxy[k]).max())
        print(f"replay={len(rows)} usable={usable} max_xy_or_vxy_error={peak:.3g} "
              f"compute_p99_ms={1000*s['compute_p99_s']:.3f} overruns={s['overruns']}")
        self.assertGreater(usable, 100)
        self.assertLess(peak, 1.e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--release", type=Path)
    p.add_argument("--recording", type=Path)
    args, tail = p.parse_known_args()
    RELEASE, RECORDING = args.release, args.recording
    unittest.main(argv=[__file__, *tail], verbosity=2)
