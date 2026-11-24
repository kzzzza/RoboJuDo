"""Same-capture k4a RGB, stationary IMU gravity and optional floor depth."""

import ctypes as C
from collections import deque

import numpy as np

from .azure_kinect import AzureKinectRGB
from .tram_fixed_pose import FixedPoseEstimator
from .vision_source import Frame


class Extrinsics(C.Structure):
    _fields_ = [("rotation", C.c_float * 9), ("translation", C.c_float * 3)]


class Intrinsics(C.Structure):
    _fields_ = [("type", C.c_int), ("count", C.c_uint), ("parameters", C.c_float * 15)]


class CameraCalibration(C.Structure):
    _fields_ = [("extrinsics", Extrinsics), ("intrinsics", Intrinsics),
                ("width", C.c_int), ("height", C.c_int), ("radius", C.c_float)]


class Calibration(C.Structure):
    _fields_ = [("depth", CameraCalibration), ("color", CameraCalibration),
                ("extrinsics", (Extrinsics * 4) * 4), ("depth_mode", C.c_int), ("color_mode", C.c_int)]


class ImuSample(C.Structure):
    _fields_ = [("temperature", C.c_float), ("acc", C.c_float * 3), ("acc_time", C.c_uint64),
                ("gyro", C.c_float * 3), ("gyro_time", C.c_uint64)]


class AzureKinectFixedPose(AzureKinectRGB):
    synchronized_images_only = True

    def __init__(self, device_index, calibration):
        super().__init__(device_index)
        self.calibration = calibration
        self.estimator = FixedPoseEstimator(calibration.rotation, calibration.translation)
        self.imu_started = False
        self.transform = None
        self.cloud = C.c_void_p()
        self.imu = deque(maxlen=4096)
        self.frame_count = 0
        self.latest_pose = None
        signatures = {
            "k4a_device_get_calibration": ([C.c_void_p, C.c_int, C.c_int, C.POINTER(Calibration)], C.c_int),
            "k4a_device_get_serialnum": ([C.c_void_p, C.c_void_p, C.POINTER(C.c_size_t)], C.c_int),
            "k4a_device_start_imu": ([C.c_void_p], C.c_int),
            "k4a_device_stop_imu": ([C.c_void_p], None),
            "k4a_device_get_imu_sample": ([C.c_void_p, C.POINTER(ImuSample), C.c_int32], C.c_int),
            "k4a_image_get_device_timestamp_usec": ([C.c_void_p], C.c_uint64),
            "k4a_capture_get_depth_image": ([C.c_void_p], C.c_void_p),
            "k4a_transformation_create": ([C.POINTER(Calibration)], C.c_void_p),
            "k4a_transformation_destroy": ([C.c_void_p], None),
            "k4a_image_create": ([C.c_int, C.c_int, C.c_int, C.c_int, C.POINTER(C.c_void_p)], C.c_int),
            "k4a_transformation_depth_image_to_point_cloud":
                ([C.c_void_p, C.c_void_p, C.c_int, C.c_void_p], C.c_int),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.sdk, name)
            function.argtypes, function.restype = args, result

    def __enter__(self):
        try:
            super().__enter__()
            factory = Calibration()
            if self.sdk.k4a_device_get_calibration(self.device, 2, 1, C.byref(factory)):
                raise RuntimeError("Cannot read k4a RGB/depth/IMU calibration")
            serial = C.create_string_buffer(256)
            size = C.c_size_t(len(serial))
            if self.sdk.k4a_device_get_serialnum(self.device, serial, C.byref(size)):
                raise RuntimeError("Cannot read k4a serial")
            expected_serial = getattr(self.calibration, "camera_serial", None)
            if expected_serial is not None and serial.value.decode() != expected_serial:
                raise ValueError("Online calibration belongs to another k4a serial")
            if self.calibration.image_size != (factory.color.width, factory.color.height):
                raise ValueError("Online k4a pose requires matching 720p calibration image_size")
            p = np.array(factory.color.intrinsics.parameters)
            if not np.allclose(self.calibration.center, p[:2], atol=1.) or abs(self.calibration.focal-p[2:4].mean()) > 1.:
                raise ValueError("Online k4a pose requires unrotated factory RGB intrinsics")
            self.accel_R = np.array(factory.extrinsics[3][1].rotation).reshape(3, 3)
            self.depth_R = np.array(factory.extrinsics[0][1].rotation).reshape(3, 3)
            self.depth_T = np.array(factory.extrinsics[0][1].translation) / 1000.
            self.depth_shape = factory.depth.height, factory.depth.width
            self.transform = self.sdk.k4a_transformation_create(C.byref(factory))
            h, w = self.depth_shape
            if not self.transform or self.sdk.k4a_image_create(8, w, h, w * 6, C.byref(self.cloud)):
                raise RuntimeError("Cannot create k4a depth point cloud")
            if self.sdk.k4a_device_start_imu(self.device):
                raise RuntimeError("Cannot start k4a IMU")
            self.imu_started = True
            return self
        except BaseException:
            self.close()
            raise

    def _capture_metadata(self, capture, color):
        t = self.sdk.k4a_image_get_device_timestamp_usec(color) / 1e6
        sample = ImuSample()
        for _ in range(4096):
            result = self.sdk.k4a_device_get_imu_sample(self.device, C.byref(sample), 0)
            if result == 2:  # K4A_WAIT_RESULT_TIMEOUT: queue drained
                break
            if result != 0:
                raise RuntimeError("k4a IMU read failed")
            self.imu.append((max(sample.acc_time, sample.gyro_time) / 1e6,
                             np.array(sample.acc) @ self.accel_R.T, np.array(sample.gyro)))
        # Future IMU samples stay buffered for their own RGB frame, never used early.
        samples = [row for row in self.imu if t - .25 <= row[0] <= t]
        acc = np.array([row[1] for row in samples]).reshape(-1, 3)
        gyro = np.array([row[2] for row in samples]).reshape(-1, 3)
        points = None
        if self.frame_count % 15 == 0:
            depth = self.sdk.k4a_capture_get_depth_image(capture)
            if depth:
                try:
                    depth_t = self.sdk.k4a_image_get_device_timestamp_usec(depth) / 1e6
                    if abs(depth_t - t) <= .02:
                        if self.sdk.k4a_transformation_depth_image_to_point_cloud(self.transform, depth, 0, self.cloud):
                            raise RuntimeError("Cannot transform k4a depth")
                        h, w = self.depth_shape
                        buffer = self.sdk.k4a_image_get_buffer(self.cloud)
                        raw = np.ctypeslib.as_array((C.c_int16 * (h*w*3)).from_address(buffer))
                        raw = raw.reshape(h, w, 3)[::4, ::4].reshape(-1, 3).astype(np.float64) / 1000.
                        points = raw[raw[:, 2] > 0] @ self.depth_R.T + self.depth_T
                finally:
                    self.sdk.k4a_image_release(depth)
        self.latest_pose = self.estimator.update(t, acc, gyro, points)
        self.frame_count += 1

    def close(self):
        if self.imu_started:
            self.sdk.k4a_device_stop_imu(self.device)
            self.imu_started = False
        if self.cloud:
            self.sdk.k4a_image_release(self.cloud)
            self.cloud = C.c_void_p()
        if self.transform:
            self.sdk.k4a_transformation_destroy(self.transform)
            self.transform = None
        super().close()


def fixed_pose_frames(device, calibration):
    with AzureKinectFixedPose(device, calibration) as camera:
        index, start = 0, None
        while True:
            rgb, captured_at = camera.read()
            if start is None:
                start = captured_at
            yield Frame(index, rgb, captured_at, captured_at - start, camera.latest_pose)
            index += 1
