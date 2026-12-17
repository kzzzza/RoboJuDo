"""CPU-only camera geometry and CLI checks without a Kinect, DDS or a robot."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_ufo_camera as cli
from video import k4a_calibration as k4
from video.root_xy import configured
from video.token_xy import Projection


def factory():
    cal = k4.Calibration()
    cal.color.width, cal.color.height = 1280, 720
    lens = cal.color.intrinsics
    lens.model, lens.count = 4, 14
    lens.v[:] = (638, 357, 900, 903, .08, -.015, .004, .003, .002, -.001, 0, 0, -.001, .002, 1)
    cal.extrinsics[3][1].rotation[:] = (0, -1, 0, 0, 0, 1, -1, 0, 0)
    cal.extrinsics[3][1].translation[:] = (20, 30, 40)
    return cal


class Geometry(unittest.TestCase):
    def test_up_direction_and_reject_motion(self):
        cal = factory()
        acc = np.tile([0., 0., -9.81], (625, 1))
        gyro = np.zeros_like(acc)
        np.testing.assert_allclose(k4.color_up(cal, acc, gyro), [0, -1, 0])
        for bad in (acc * .5, acc * np.nan, acc[:5]):
            with self.assertRaises(ValueError):
                k4.color_up(cal, bad, gyro)
        gyro[55, 2] = .5
        with self.assertRaises(ValueError):
            k4.color_up(cal, acc, gyro)
        gyro[:] = 0
        acc[55, 0] += 1.
        with self.assertRaises(ValueError):
            k4.color_up(cal, acc, gyro)

    def test_rotation_and_distortion(self):
        cal = factory()
        for turns in range(4):
            up = np.array([[0,-1,0], [-1,0,0], [0,1,0], [1,0,0]][turns])
            params = k4.camera_parameters(cal, up, 90 * turns)
            np.testing.assert_allclose(params["up"], [0, -1, 0])
            K = np.array(params["intrinsic"], dtype=float)
            d = np.array(params["distortion"])
            # Match actual clockwise image rotation for an off-center pixel.
            pixel = np.array([990., 215.])
            width, height = 1280, 720
            ray = cv2.undistortPoints(pixel.reshape(1, 1, 2),
                    np.array([[900.,0,638],[0,903,357],[0,0,1]]),
                    np.array([.08,-.015,.002,-.001,.004,.003,.002,-.001])).reshape(2)
            for _ in range(turns):
                pixel = np.array([height - 1 - pixel[1], pixel[0]])
                ray = np.array([-ray[1], ray[0]])
                width, height = height, width
            self.assertEqual(params["image_size"], [width, height])
            np.testing.assert_allclose(cv2.undistortPoints(pixel.reshape(1,1,2), K, d).reshape(2),
                                       ray, atol=1e-7)
        with self.assertRaises(ValueError):
            k4.camera_parameters(cal, np.array([0, 1, 0]), 0)
        cal.color.intrinsics.count = 8
        with self.assertRaises(ValueError):
            k4.camera_parameters(cal, np.array([0, -1, 0]), 0)

    def test_tilted_floor_and_clutter(self):
        up = np.array([0., -np.cos(.3), -np.sin(.3)])
        x, z = np.meshgrid(np.linspace(-1., 1., 40), np.linspace(1., 3., 30))
        xyz = np.column_stack((x.ravel(), ((-1.26 - z * up[2]) / up[1]).ravel(), z.ravel()))
        xyz += np.random.default_rng(4).normal(scale=.004, size=xyz.shape)
        table = xyz[:650] + .8 * up
        self.assertAlmostEqual(k4.floor_height(np.vstack((xyz, table)), up), 1.26, places=2)
        for bad in ([], xyz[:20], np.zeros_like(xyz), np.column_stack((x.ravel(), z.ravel(), np.ones(x.size)))):
            with self.assertRaises(ValueError):
                k4.floor_height(bad, up)

    def test_old_projection_and_corrected_rays(self):
        p = k4.camera_parameters(factory(), np.array([0, -1, 0]), 0)
        fields = p["intrinsic"], p["up"], 1.2, p["image_size"]
        b = [940, 130, 1100, 640]
        cam = [1., 0., .2, 0., 0.]
        original = Projection(*fields).features(b, cam)
        zero = Projection(*fields, distortion=[0.]*8).features(b, cam)
        np.testing.assert_allclose(original, zero, atol=1e-12)
        corrected = Projection(*fields, distortion=p["distortion"]).features(b, cam)
        self.assertTrue(np.isfinite(corrected).all())
        self.assertLess(corrected[0, 0], original[0, 0])
        with self.assertRaises(ValueError):
            Projection(*fields, distortion=[np.nan]*8)

    def test_imu_stops_on_error(self):
        camera = k4.CalibrationCamera.__new__(k4.CalibrationCamera)
        camera.device, camera.sdk = 23, Mock()
        camera.sdk.k4a_device_start_imu.return_value = 0
        camera.sdk.k4a_device_get_imu_sample.return_value = 1
        with self.assertRaises(RuntimeError):
            camera._up()
        camera.sdk.k4a_device_stop_imu.assert_called_once_with(23)


class CalibrationCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.output = folder / "test camera.json"
        self.weights = folder / "token.npz"
        np.savez(self.weights, affine=np.zeros((5, 1024)), bias=[1., 0., .2, 0., 0.],
                 geometric=[[1., 1.], [0., 0.], [0., 0.]], tau=.045)
        self.args = ["--output", str(self.output)]
        self.digest = hashlib.sha256(self.weights.read_bytes()).hexdigest()

    def test_round_trip_and_recalibration(self):
        params = k4.camera_parameters(factory(), np.array([0,-1,0]), 0)
        with patch.object(cli, "TOKEN_SHA256", self.digest), patch.object(cli, "CalibrationCamera") as camera, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            camera.return_value.measure.return_value = dict(params, height_m=1.25)
            cli.main(self.args)
            camera.return_value.measure.assert_called_once_with(None, 0)
            self.assertEqual(json.loads(self.output.read_text())["coefficients"], "token.npz")
            tracker = configured(self.output)
            self.assertEqual(tracker.height, 1.25)
            self.assertIsNotNone(tracker.lens)
            before = self.output.read_bytes()
            with self.assertRaises(SystemExit):
                cli.main(self.args)
            camera.return_value.measure.return_value = dict(params, height_m=-1)
            with self.assertRaises(SystemExit):
                cli.main(self.args + ["--overwrite"])
            self.assertEqual(self.output.read_bytes(), before)

    def test_invalid_args_and_weights_rejected_before_open(self):
        with patch.object(cli, "CalibrationCamera") as camera, redirect_stderr(io.StringIO()):
            for args in (["--height-m", "nan"], ["--camera", "-1"], ["--camera-rotate", "45"], []):
                with self.assertRaises(SystemExit):
                    cli.main(self.args + args)
            self.weights.unlink()
            with self.assertRaises(SystemExit):
                cli.main(self.args)
            camera.assert_not_called()
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
