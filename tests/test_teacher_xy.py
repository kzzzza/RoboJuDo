"""CPU tests for Teacher XY with synthetic coefficients and no camera or robot stack."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np


class TeacherXY(unittest.TestCase):
    def setUp(self):
        # Allow relative imports from video/ without importing the robot SDK.
        package = ModuleType("_xy_test_video")
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "robojudo/video")]
        modules = patch.dict(sys.modules, {package.__name__: package})
        modules.start()
        self.addCleanup(modules.stop)
        self.reader = importlib.import_module(package.__name__ + ".root_xy")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.camera = folder / "camera.json"
        weights = folder / "token.npz"
        np.savez(weights, affine=np.zeros((5, 1024)), bias=[1., 0., .2, 0., 0.],
                 geometric=[[1., 1.], [0., 0.], [0., 0.]], tau=.045)
        self.config = dict(schema="rgb-bfm-hmr2-xy-v1", coefficients=weights.name,
                           sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                           intrinsic=[[1000, 0, 640], [0, 1000, 360], [0, 0, 1]],
                           up=[0, -1, 0], height_m=1.2, image_size=[1280, 720])
        self.camera.write_text(json.dumps(self.config), encoding="utf-8")
        env = patch.dict(os.environ, {"RGB_BFM_XY_CONFIG": str(self.camera)})
        env.start()
        self.addCleanup(env.stop)

    def test_explicit_opt_in_and_integrity(self):
        with patch.dict(os.environ, {"RGB_BFM_XY_CONFIG": ""}):
            self.assertIsNone(self.reader.configured())
        self.assertEqual(self.reader.configured().mode, "hmr2")
        for invalid in (dict(sha256="0" * 64), dict(up=[0, 1, 0]), dict(height_m=0)):
            self.camera.write_text(json.dumps(dict(self.config, **invalid)), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.reader.configured()

    def test_capture_clock_and_reacquisition(self):
        tracker = self.reader.configured()
        root = np.array([.2, -.4, .78])
        def sample(i, x):
            box = None if x is None else [560 + x, 200, 720 + x, 600]
            return tracker.update(root, box, i / 30, visual=np.zeros(1024))
        np.testing.assert_array_equal(sample(0, 0), root[:2])
        moved = sample(1, 30)
        self.assertGreater(moved[0], root[0])
        with self.assertRaises(ValueError):
            sample(1, 30)
        for tick in range(2, 7):
            np.testing.assert_array_equal(sample(tick, None), moved)
        self.assertTrue(tracker.disabled)
        np.testing.assert_array_equal(sample(7, 120), moved)
        self.assertFalse(tracker.disabled)
        np.testing.assert_array_equal(sample(20, -120), moved)
        tracker.reset()
        np.testing.assert_array_equal(sample(0, 10), root[:2])
        np.testing.assert_array_equal(root, [.2, -.4, .78])


if __name__ == "__main__":
    unittest.main()
