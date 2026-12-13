"""Run with the standard library unittest runner. No model files required."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


class TestPolicyOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Isolate policy selection from hardware and vision backend imports.
        path = Path(__file__).resolve().parents[1] / "robojudo/deploy/models.py"
        spec = importlib.util.spec_from_file_location("_trial_models", path)
        cls.models = importlib.util.module_from_spec(spec)
        backend = SimpleNamespace(outputs={"z", "root_quaternion"}, reference_max_age_s=None)
        backends = SimpleNamespace(backend_type=lambda _: backend)
        with patch.dict(sys.modules, {spec.name: cls.models, "robojudo.video.backends": backends}):
            spec.loader.exec_module(cls.models)

    def setUp(self):
        self.cfg = SimpleNamespace(policy=SimpleNamespace(policy_type="UfoCFull4Policy", yaw_blend="full"))
        self.args = SimpleNamespace(latent_variant=None, policy_path=None)

    def test_explicit_modes(self):
        for mode in ("mid", "adaptive", "full"):
            with self.subTest(mode=mode):
                self.args.yaw_blend = mode
                self.models.configure_policy_options(self.cfg, self.args)
                self.assertEqual(self.cfg.policy.yaw_blend, mode)

    def test_omitted_option_preserves_config(self):
        self.models.configure_policy_options(self.cfg, self.args)
        self.assertEqual(self.cfg.policy.yaw_blend, "full")
        self.args.yaw_blend = None
        self.cfg.policy.yaw_blend = "mid"
        self.models.configure_policy_options(self.cfg, self.args)
        self.assertEqual(self.cfg.policy.yaw_blend, "mid")

    def test_invalid_mode_or_policy(self):
        self.args.yaw_blend = "off"
        with self.assertRaisesRegex(ValueError, "--yaw-blend"):
            self.models.configure_policy_options(self.cfg, self.args)
        self.args.yaw_blend = "full"
        for kind in ("UfoM0Policy", "OtherPolicy"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "C_full4"):
                self.cfg.policy.policy_type = kind
                self.models.configure_policy_options(self.cfg, self.args)


if __name__ == "__main__":
    unittest.main()
