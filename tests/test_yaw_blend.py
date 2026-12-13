"""Run with the standard library unittest runner. No model files required."""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location("blend", Path(__file__).resolve().parents[1]
                                              / "robojudo/policy/yaw_blend.py")
blend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blend)


class TestBlend(unittest.TestCase):
    def setUp(self):
        self.raw, self.full = np.eye(2, 256, dtype=np.float32) * 16

    def test_identity(self):
        self.assertIs(blend.YawBlend().apply(self.raw, self.full, 0, 0, 0), self.full)
        with self.assertRaises(ValueError):
            blend.YawBlend("off")

    def test_mid_and_cancellation(self):
        gate = blend.YawBlend("mid")
        np.testing.assert_allclose(gate.apply(self.raw, self.full, 0, 0, 0),
                                   (self.raw + self.full) / math.sqrt(2), rtol=1e-6)
        self.assertIs(gate.apply(-self.full, self.full, 0, 0, 0), self.full)
        self.assertEqual(gate.fallbacks, 1)

    def test_trim_wrap_turn_reset(self):
        gate = blend.YawBlend("adaptive")
        for i in range(30):
            cmd = (math.pi - 0.0001) * (-1 if i % 2 else 1)
            z = gate.apply(self.raw, self.full, cmd, cmd - 0.4, 0.4)
            self.assertAlmostEqual(float(np.linalg.norm(z)), 16, places=5)
            self.assertEqual(z.dtype, np.float32)
        self.assertEqual(gate.strength, 0.5)
        for i in range(4):
            gate.apply(self.raw, self.full, i * 0.03, i * 0.03, 0)
        self.assertEqual(gate.strength, 1)
        gate.reset()
        self.assertIsNone(gate.previous)
        self.assertEqual(gate.turn, 0)
        self.assertIs(gate.apply(self.raw, self.full, 0, 0, 0), self.full)

    def test_large_error_and_invalid(self):
        gate = blend.YawBlend("adaptive")
        for step in range(40):
            gate.apply(self.raw, self.full, 0, 0.1 if step >= 30 else 0, 0)
            if step > 34:
                self.assertEqual(gate.strength, 1)
        with self.assertRaises(ValueError):
            gate.apply(self.raw, self.full, math.nan, 0, 0)


if __name__ == "__main__":
    unittest.main()
