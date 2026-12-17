"""One-shot Azure Kinect DK measurements, using the same modes as AzureKinectRGB."""
import ctypes as ct
import time

import numpy as np

from .azure_kinect import AzureKinectRGB

# k4a/k4atypes.h (Sensor SDK 1.4.2), native alignment. Extrinsics are
# indexed by [source][target]. 3-D positions and translations are in mm.
DEPTH, COLOR, ACCEL = 0, 1, 3
BROWN_CONRADY = 4
Float2, Float3 = ct.c_float * 2, ct.c_float * 3


class Extrinsics(ct.Structure):
    _fields_ = [("rotation", ct.c_float * 9), ("translation", Float3)]


class Intrinsics(ct.Structure):
    _fields_ = [("model", ct.c_int), ("count", ct.c_uint), ("v", ct.c_float * 15)]


class Camera(ct.Structure):
    _fields_ = [("extrinsics", Extrinsics), ("intrinsics", Intrinsics),
                ("width", ct.c_int), ("height", ct.c_int), ("radius", ct.c_float)]


class Calibration(ct.Structure):
    _fields_ = [("depth", Camera), ("color", Camera), ("extrinsics", (Extrinsics * 4) * 4),
                ("depth_mode", ct.c_int), ("color_resolution", ct.c_int)]


class ImuSample(ct.Structure):
    _fields_ = [("temperature", ct.c_float), ("acc", Float3), ("acc_us", ct.c_uint64),
                ("gyro", Float3), ("gyro_us", ct.c_uint64)]


def _bind(sdk):
    ptr = ct.c_void_p
    signatures = {
        "k4a_device_get_calibration": (ct.c_int, [ptr, ct.c_int, ct.c_int, ct.POINTER(Calibration)]),
        "k4a_device_start_imu": (ct.c_int, [ptr]),
        "k4a_device_stop_imu": (None, [ptr]),
        "k4a_device_get_imu_sample": (ct.c_int, [ptr, ct.POINTER(ImuSample), ct.c_int32]),
        "k4a_capture_get_depth_image": (ptr, [ptr]),
        "k4a_calibration_2d_to_3d": (ct.c_int, [ct.POINTER(Calibration), ct.POINTER(Float2),
                                               ct.c_float, ct.c_int, ct.c_int,
                                               ct.POINTER(Float3), ct.POINTER(ct.c_int)]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(sdk, name)
        function.restype, function.argtypes = result, args


def color_up(cal, acc, gyro):
    """A stationary accelerometer measures specific force pointing upward."""
    a = np.asarray(acc, dtype=float)
    w = np.asarray(gyro, dtype=float)
    if (len(a) < 200 or a.shape != (len(a), 3) or a.shape != w.shape
            or not np.isfinite(a).all() or not np.isfinite(w).all()):
        raise ValueError("Insufficient or invalid IMU samples")
    mean = a.mean(axis=0)
    if (abs(np.linalg.norm(mean) - 9.81) > .35
            or np.linalg.norm(a - mean, axis=1).max() > .55
            or np.linalg.norm(w, axis=1).max() > .08):
        raise ValueError("Camera moved or IMU unstable. Keep the camera still and retry")
    rotation = np.array(cal.extrinsics[ACCEL][COLOR].rotation, dtype=float).reshape(3, 3)
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or np.linalg.det(rotation) < .99):
        raise ValueError("Invalid accelerometer-to-color rotation")
    return rotation @ mean / np.linalg.norm(mean)


def camera_parameters(cal, up, rotate):
    """Express K, OpenCV distortion and up in the detector's rotated frame."""
    lens = cal.color.intrinsics
    if lens.model != BROWN_CONRADY or not 14 <= lens.count <= 15:
        raise ValueError("Expected Azure Kinect Brown-Conrady RGB calibration")
    width, height = cal.color.width, cal.color.height
    cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, _, _, p2, p1, _ = lens.v
    if (not np.isfinite(lens.v[:14]).all() or not 0 < cx < width
            or not 0 < cy < height or min(fx, fy) <= 0):
        raise ValueError("Invalid RGB intrinsics")
    for _ in range(rotate // 90):
        # Clockwise quarter-turn around the optical axis, including decentering.
        cx, cy, fx, fy = height - 1 - cy, cx, fy, fx
        width, height = height, width
        up = np.array([-up[1], up[0], up[2]])
        p1, p2 = p2, -p1
    if up[1] > -.65:
        raise ValueError("RGB image not upright or too steep. Check mounting and --camera-rotate")
    return dict(image_size=[width, height], intrinsic=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                distortion=[k1, k2, p1, p2, k3, k4, k5, k6], up=up.tolist(), camera_rotate=rotate)


def floor_height(points, up):
    """Find the lowest well-supported horizontal plane in color coordinates (m)."""
    xyz = np.asarray(points, dtype=float).reshape(-1, 3)
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > .25) & (xyz[:, 2] < 4.)]
    heights = -(xyz @ up)
    # With gravity known, a horizontal plane is a peak in signed distance.
    counts, edges = np.histogram(heights, bins=np.arange(.30, 3.56, .02))
    minimum = max(85, int(.06 * len(xyz)))
    smooth = np.convolve(counts, [1, 1, 1], mode="same")
    peaks = np.where((smooth >= minimum) & (smooth >= np.roll(smooth, 1))
                     & (smooth >= np.roll(smooth, -1)))[0]
    for index in reversed(peaks):
        mask = np.abs(heights - (edges[index] + .01)) < .03
        if mask.sum() < minimum:
            continue
        h = np.median(heights[mask])
        support = xyz[np.abs(heights - h) < .025]
        if len(support) < minimum:
            continue
        # Reject thin wall slices, noisy returns and planes tilted relative to gravity.
        _, spread, basis = np.linalg.svd(support - support.mean(0), full_matrices=False)
        if (spread[1] / np.sqrt(len(support)) >= .12
                and abs(basis[-1] @ up) > .998
                and np.median(np.abs(support @ up + h)) < .012
                and np.mean(heights > h + .08) < .03 and .35 <= h <= 3.5):
            return float(h)
    raise ValueError("No reliable floor. Clear the floor in view or supply --height-m")


class CalibrationCamera(AzureKinectRGB):
    def _capture_metadata(self, capture, color):
        if not self.need_depth:
            return
        sdk = self.sdk
        image = sdk.k4a_capture_get_depth_image(capture)
        if not image:
            raise RuntimeError("Missing depth image. Retry or supply --height-m")
        try:
            w = sdk.k4a_image_get_width_pixels(image)
            h = sdk.k4a_image_get_height_pixels(image)
            stride = sdk.k4a_image_get_stride_bytes(image)
            buf = sdk.k4a_image_get_buffer(image)
            if (w, h) != (self.cal.depth.width, self.cal.depth.height) or stride < w * 2 or not buf:
                raise RuntimeError("Invalid depth image")
            raw = np.ctypeslib.as_array(ct.cast(buf, ct.POINTER(ct.c_uint8)), shape=(h, stride))
            self.depth = raw[:, :2*w].view("<u2")[6::12, 6::12].copy()
        finally:
            sdk.k4a_image_release(image)

    def _cloud(self):
        # Query sparse pixels only. The SDK handles depth distortion and the
        # translation to the RGB optical center, even for an off-axis camera.
        point, valid = Float3(), ct.c_int()
        cloud = []
        for row, col in zip(*np.nonzero(self.depth)):
            pixel = Float2(12 * col + 6, 12 * row + 6)
            result = self.sdk.k4a_calibration_2d_to_3d(
                ct.byref(self.cal), ct.byref(pixel), float(self.depth[row, col]),
                DEPTH, COLOR, ct.byref(point), ct.byref(valid))
            if result:
                raise RuntimeError("Kinect depth unprojection failed")
            if valid.value:
                cloud.append(point[:])
        return np.asarray(cloud, dtype=float).reshape(-1, 3) * .001

    def _up(self):
        sample = ImuSample()
        if self.sdk.k4a_device_start_imu(self.device):
            raise RuntimeError("Cannot start the Kinect IMU")
        try:
            acc, gyro = [], []
            first = previous = None
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                status = self.sdk.k4a_device_get_imu_sample(self.device, ct.byref(sample), 500)
                if status == 2:  # K4A_WAIT_RESULT_TIMEOUT
                    continue
                if status:
                    raise RuntimeError("Kinect IMU read failed")
                stamp = sample.acc_us
                if previous is not None and stamp <= previous:
                    raise RuntimeError("Non-increasing IMU timestamp")
                previous = stamp
                if first is None:
                    first = stamp
                if stamp - first < 250_000:
                    continue
                acc.append(sample.acc[:])
                gyro.append(sample.gyro[:])
                if stamp - first >= 1_250_000:
                    return color_up(self.cal, acc, gyro)
            raise RuntimeError("Timed out waiting for Kinect IMU samples")
        finally:
            self.sdk.k4a_device_stop_imu(self.device)

    def measure(self, height, rotate):
        self.need_depth = height is None
        self.synchronized_images_only = self.need_depth
        _bind(self.sdk)
        with self:
            self.cal = Calibration()
            if self.sdk.k4a_device_get_calibration(self.device, self.config.depth_mode,
                                                    self.config.color_resolution, ct.byref(self.cal)):
                raise RuntimeError("Cannot read Kinect factory calibration")
            up = self._up()
            result = camera_parameters(self.cal, up, rotate)
            # Drain frames queued during IMU capture and check real RGB size.
            for _ in range(5):
                rgb, _ = self.read()
            if rgb.shape[:2] != (self.cal.color.height, self.cal.color.width):
                raise RuntimeError("RGB stream size differs from factory calibration")
            if self.need_depth:
                estimates = []
                for _ in range(5):
                    self.read()
                    estimates.append(floor_height(self._cloud(), up))
                if np.ptp(estimates) > .04:
                    raise ValueError("Floor height varies across frames. Retry or supply --height-m")
                height = float(np.median(estimates))
            result["height_m"] = height
            return result
