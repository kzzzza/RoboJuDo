"""CPU diagnostics with real G1 FK/B, synthetic decoder and no robot imports."""
from collections import deque
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

# Avoid loading RoboJuDo's hardware stack at test collection time.
VIDEO = Path(__file__).resolve().parents[1] / "robojudo/video"
spec = importlib.util.spec_from_file_location("teacher_velocity", VIDEO / "teacher_velocity.py")
velocity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(velocity)
endpoint_observations, velocity_options = velocity.endpoint_observations, velocity.velocity_options

T = np.arange(50) / 30
BOTH = dict(angular=True, joint=True)


def trajectory(t):
    quat = Rotation.from_euler("z", t).as_quat()[:, [3, 0, 1, 2]]
    quat[::2] *= -1
    return dict(root_trans=np.column_stack((t, t * 0, t * 0 + .8)),
                root_rot_quat=quat, dof=np.broadcast_to(t[:, None], (50, 29)))


def decoder(adapter, ufo_bfm):
    # Load the actual compute/reset methods without the camera/robot stack.
    path = Path(__file__).resolve().parents[1] / "robojudo/video/teacher.py"
    spec = importlib.util.spec_from_file_location("probe.teacher", path)
    teacher = importlib.util.module_from_spec(spec)
    modules = {"probe": ModuleType("probe"), "probe.teacher_velocity": velocity,
               "probe.vision_worker": SimpleNamespace(Sample=None, VisionWorker=object),
               "probe.vision_fast": SimpleNamespace(FastVisionWorker=object)}
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(teacher)
    head = teacher.TeacherDecoderB.__new__(teacher.TeacherDecoderB)
    head.device, head.adapter = "cpu", adapter
    head.backward = ufo_bfm.BackwardEncoder()
    head.decoder = lambda u: u[:, :38]
    head.to_quaternion = lambda x: torch.tensor([[1., 0., 0., 0.]])
    head.timings, head.velocity = deque(), {}
    head.reset()
    return head


class Velocity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("RGB_ADAPTER_ROOT"):
            raise unittest.SkipTest("S4 adapter resources required")
        from beyondretarget.lib.util import ufo_bfm
        cls.ufo_bfm = ufo_bfm
        cls.adapter = ufo_bfm.StateAdapter(SimpleNamespace(
            xml_path=ufo_bfm.RESOURCE_DIR / "g1_29dof.xml",
            model_to_xml_dof=ufo_bfm.EXPECTED_MODEL_TO_XML))

    def test_switches(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(velocity_options(), {})
            os.environ["RGB_BFM_TEACHER_ANGULAR"] = "1"
            self.assertEqual(velocity_options(), {"angular": True})
            os.environ["RGB_BFM_TEACHER_VALID_DT"] = "true"
            with self.assertRaises(ValueError):
                velocity_options()

    def test_isolation(self):
        raw = trajectory(T)
        raw["dof"] = raw["dof"] ** 2
        s, p = self.adapter.observations(raw, T)
        a, b = endpoint_observations(self.adapter, raw, T)
        np.testing.assert_array_equal(a, s[-1:])
        np.testing.assert_array_equal(b, p[-1:])
        a, b = endpoint_observations(self.adapter, raw, T, joint=True)
        np.testing.assert_allclose(a[0, 29:58], T[-1] + T[-2])
        np.testing.assert_array_equal(b, p[-1:])
        with patch.object(self.adapter, "forward_kinematics", wraps=self.adapter.forward_kinematics) as fk:
            a, b = endpoint_observations(self.adapter, raw, T, angular=True)
            self.assertEqual(fk.call_count, 1)
        np.testing.assert_array_equal(a[0, :61], s[-1, :61])
        np.testing.assert_array_equal(b[0, :370], p[-1, :370])
        np.testing.assert_allclose(a[0, 63], .25)
        np.testing.assert_allclose(b[0, 372], 1.)
        print("root omega legacy, angular", p[-1, 372], b[0, 372])

    def test_gaps(self):
        for gap in (1, 2, 4, 50):
            age = (np.arange(50) - 49) % gap
            raw = trajectory(T - age / 30)
            a, b = endpoint_observations(self.adapter, raw, T, valid_dt=True,
                                           valid=age == 0, prefix_age=age[0], **BOTH)
            np.testing.assert_allclose(a[0, 29:58], 1.)
            np.testing.assert_allclose(b[0, 372], 1.)
            np.testing.assert_allclose(b[0, 277:280], [np.cos(T[-1]), -np.sin(T[-1]), 0.], atol=1e-6)
            print("gap, joint, omega, root speed", gap, a[0, 29], b[0, 372], np.linalg.norm(b[0, 277:280]))
        with self.assertRaises(ValueError):
            endpoint_observations(self.adapter, raw, T, valid_dt=True, valid=np.zeros(50, bool))

    def test_body_axes(self):
        # Independent numerical reference using full-window world rotvecs.
        from scipy.ndimage import gaussian_filter1d
        raw = trajectory(T)
        raw["root_rot_quat"] = Rotation.from_euler(
            "xyz", np.c_[.2*T, T**2, -.3*T]).as_quat()[:, [3, 0, 1, 2]]
        _, _, diag = self.adapter.observations(raw, T, diagnostics=True)
        rb = diag["body_quat"]
        delta = self.ufo_bfm.unit(self.ufo_bfm.mul(rb[1:], self.ufo_bfm.inv(rb[:-1])))
        w = Rotation.from_quat(delta.reshape(-1, 4)).as_rotvec().reshape(49, 31, 3) * 30
        w = gaussian_filter1d(np.r_[w, w[-1:]], 2, axis=0, mode="nearest")[-1]
        root = Rotation.from_quat(rb[-1, 0])
        fwd = root.as_matrix()[:, 0]
        local = Rotation.from_euler("z", -np.arctan2(fwd[1], fwd[0]))
        a, b = endpoint_observations(self.adapter, raw, T, **BOTH)
        np.testing.assert_allclose(a[0, 61:], root.inv().apply(w[0]) * .25, atol=1e-6)
        np.testing.assert_allclose(b[0, 370:], local.apply(w).ravel(), atol=1e-6)

    def test_capture_clock(self):
        head = decoder(self.adapter, self.ufo_bfm)
        head.velocity = dict(**BOTH, valid_dt=True)
        head.reset()
        head.compute(torch.zeros(1024), 0., captured_at=9.)
        head.compute(torch.full((1024,), .09), 3 / 30, captured_at=9.09)
        np.testing.assert_allclose(head.last_state["state"][29:58], 1., atol=1e-6)
        for clock in (9.09, 8., float("nan")):
            with self.assertRaises(ValueError):
                head.compute(torch.zeros(1024), 4 / 30, captured_at=clock)
        self.assertEqual(head.last_index, 3)
        head.compute(torch.full((1024,), .10), 4 / 30, captured_at=9.091)
        np.testing.assert_allclose(head.last_state["state"][29:58], .6, atol=1e-6)
        head.reset()
        head.compute(torch.full((1024,), .10), 0, captured_at=1.)
        np.testing.assert_allclose(head.last_state["state"][29:58], 0.)

    def test_teacher(self):
        head = decoder(self.adapter, self.ufo_bfm)
        z, _, _ = head.compute(torch.zeros(1024), 0.)
        raw = trajectory(T * 0)
        raw["root_trans"][:] = 0
        expected = head.backward.encode(*self.adapter.observations(raw, (np.arange(50) - 49) / 30))
        np.testing.assert_allclose(z, expected[-1], atol=3e-5)
        head.velocity = dict(**BOTH, valid_dt=True)
        head.reset()
        head.compute(torch.zeros(1024), 0.)
        for tick in (0, -1, 51):
            with self.assertRaises(ValueError):
                head.compute(torch.zeros(1024), tick / 30)
        head.compute(torch.ones(1024), 50 / 30)
        np.testing.assert_allclose(head.last_state["state"][29:58], .6)
        head.reset()
        head.compute(torch.ones(1024), 0.)
        np.testing.assert_allclose(head.last_state["state"][29:58], 0.)


if __name__ == "__main__":
    unittest.main()
