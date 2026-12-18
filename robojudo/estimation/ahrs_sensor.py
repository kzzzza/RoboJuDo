"""Lossless 200Hz pelvis AHRS in an isolated CPU process for Heading.

The process owns no DDS channels or command publisher. Native 200/500/1000Hz samples
are checked/resampled by the shared stream contract before this engine runs.
"""

import gc
import multiprocessing as mp
import os
import queue
import time
from collections import deque

import numpy as np
import torch

from robojudo.environment.utils.g1_dds import DDS_SOURCE_CLOCK

from robojudo.video.cpu_affinity import pin_cpu
from .h_feedback import HFeedback, MTFeedback, MT_REST, MT_UNAVAILABLE, UNAVAILABLE
from .sensor_stream import EstimatorFault, SensorResampler, SensorSample
from robojudo.estimation.ahrs_math import ahrs, matrix, stationary_initialization

SAMPLE_DT = 0.005
NATIVE_RATES_HZ = (200, 500, 1000)
CALIBRATION_SAMPLES = 200
# Absorb native DDS delivery bursts independently of the estimate age deadline.
RAW_SENSOR_BUFFER_CAPACITY = 512
IMU_OFFSET = np.array([0.04525, 0.0, -0.08339])
IMU_ROTATION = np.eye(3)


class SensorEngine:
    def __init__(self, directory=None, *, imu_offset=IMU_OFFSET, imu_rotation=IMU_ROTATION,
                 calibration_samples=CALIBRATION_SAMPLES):
        self.calibration_samples = calibration_samples
        # directory is accepted for the common pipeline/process factory; this
        # estimator has no FK, contact network, Actor model dependency.
        self.offset = np.asarray(imu_offset, dtype=np.float64)
        self.rotation = np.asarray(imu_rotation, dtype=np.float64)
        if (
            self.offset.shape != (3,)
            or self.rotation.shape != (3, 3)
            or not np.isfinite(self.offset).all()
            or not np.isfinite(self.rotation).all()
            or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(self.rotation), 1.0, atol=1e-8)
        ):
            raise EstimatorFault("Invalid pelvis IMU extrinsics")
        self.previous_time = None
        self.previous_gyro = None
        self.calibrate(active=False)

    def calibrate(self, *, active=True):
        self.active = active
        self.ready = False
        self.count = 0
        self.stationary_gyro = []
        self.stationary_force = []
        self.stationary_alpha = []
        self.bias = np.zeros(3, dtype=np.float32)
        self.quaternion = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        # A new epoch discards the old angular derivative as well. The raw
        # resampler remains continuous and still detects a missing native tick.
        self.previous_gyro = None
        self.previous_time = None

    def _clear_stationary(self):
        self.count = 0
        self.stationary_gyro.clear()
        self.stationary_force.clear()
        self.stationary_alpha.clear()

    def step(self, sample):
        values = np.concatenate((sample.q, sample.dq, sample.gyro, sample.force))
        if (
            sample.q.shape != (29,)
            or sample.dq.shape != (29,)
            or sample.gyro.shape != (3,)
            or sample.force.shape != (3,)
            or not np.isfinite(values).all()
            or not np.isfinite([sample.timestamp, sample.received_at]).all()
        ):
            raise EstimatorFault("Invalid Heading sensor sample")
        if self.previous_time is not None and abs(sample.timestamp - self.previous_time - SAMPLE_DT) > 1e-5:
            raise EstimatorFault("Missing/out-of-order 200Hz AHRS sample")
        self.previous_time = sample.timestamp
        gyro = self.rotation @ sample.gyro
        alpha = np.zeros(3) if self.previous_gyro is None else (gyro - self.previous_gyro) / SAMPLE_DT
        self.previous_gyro = gyro.copy()
        # The supplied Controller casts the transformed gyro to float32 before
        # subtracting its float32 bias; preserve that exact policy-side order.
        omega = gyro.astype(np.float32) - self.bias
        force_body = self.rotation @ sample.force
        force = force_body - np.cross(alpha, self.offset) - np.cross(omega, np.cross(omega, self.offset))
        gyro_norm = float(np.linalg.norm(gyro))
        dq_max = float(np.max(np.abs(sample.dq)))
        force_norm = float(np.linalg.norm(force))
        upright = float(force[2] / max(force_norm, 1e-12))
        stable = gyro_norm < 0.15 and dq_max < 0.5 and abs(force_norm - 9.81) < 1.0 and upright > np.cos(np.deg2rad(30))
        newly_ready = False
        if self.active and not self.ready:
            if stable:
                self.stationary_gyro.append(gyro.copy())
                self.stationary_force.append(force_body.copy())
                self.stationary_alpha.append(alpha.copy())
                self.count += 1
                if self.count == self.calibration_samples:
                    gyros = np.asarray(self.stationary_gyro)
                    candidate_bias = gyros.mean(axis=0).astype(np.float32)
                    angular = gyros - candidate_bias
                    forces = (
                        np.asarray(self.stationary_force)
                        - np.cross(self.stationary_alpha, self.offset)
                        - np.cross(angular, np.cross(angular, self.offset))
                    )
                    mean_force = forces.mean(axis=0).astype(np.float32)
                    # Match Controller.reset as well as its per-frame IMU math.
                    # Stable-looking samples can have a nonphysical vector mean
                    # if their force directions oscillate during the window.
                    if not np.isfinite(mean_force).all() or not 8 <= np.linalg.norm(mean_force) <= 12:
                        self._clear_stationary()
                    else:
                        self.bias = candidate_bias
                        with torch.inference_mode():
                            self.quaternion = stationary_initialization(torch.from_numpy(mean_force[None]))
                        self.ready = newly_ready = True
                        omega = gyro.astype(np.float32) - self.bias
                        force = (
                            force_body - np.cross(alpha, self.offset) - np.cross(omega, np.cross(omega, self.offset))
                        )
                        self.stationary_gyro.clear()
                        self.stationary_force.clear()
                        self.stationary_alpha.clear()
            else:
                self._clear_stationary()
        with torch.inference_mode():
            if self.ready and not newly_ready:
                self.quaternion = ahrs(
                    self.quaternion,
                    torch.as_tensor(omega, dtype=torch.float32)[None],
                    torch.as_tensor(force, dtype=torch.float32)[None],
                )
            elif not self.ready:
                self.quaternion = stationary_initialization(torch.as_tensor(force, dtype=torch.float32)[None])
            rotation = matrix(self.quaternion)[0].numpy().copy()
            quat = self.quaternion[0].numpy().copy()
        result = dict(
            ready=self.ready,
            count=self.count,
            calibration_active=self.active and not self.ready,
            quaternion=quat,
            R=rotation,
            q=sample.q.astype(np.float32).copy(),
            dq=sample.dq.astype(np.float32).copy(),
            omega=omega.astype(np.float32),
            force=force.astype(np.float32),
            raw_gyro=sample.gyro.astype(np.float32).copy(),
            raw_force=sample.force.astype(np.float32).copy(),
            bias=self.bias.copy(),
            timestamp=sample.timestamp,
            received_at=sample.received_at,
            gyro_norm=gyro_norm,
            dq_max=dq_max,
            force_norm=float(np.linalg.norm(force)),
            upright=upright,
        )
        if not all(np.isfinite(result[key]).all() for key in ("quaternion", "R", "q", "dq", "omega", "force", "bias")):
            raise EstimatorFault("Nonfinite Heading AHRS estimate")
        return result


HEADER = (
    "epoch",
    "ready",
    "timestamp",
    "received_at",
    "processed_at",
    "count",
    "compute_s",
    "compute_max_s",
    "samples",
    "compute_p99_s",
    "overruns",
    "gyro_norm",
    "dq_max",
    "force_norm",
    "upright",
    "calibration_active",
)
ARRAYS = (
    ("quaternion", 4, (4,)),
    ("R", 9, (3, 3)),
    ("q", 29, (29,)),
    ("dq", 29, (29,)),
    ("omega", 3, (3,)),
    ("force", 3, (3,)),
    ("raw_gyro", 3, (3,)),
    ("raw_force", 3, (3,)),
    ("bias", 3, (3,)),
)
SNAPSHOT_SIZE = len(HEADER) + sum(item[1] for item in ARRAYS)


def _run(directory, raw, commands, shared, started, stop, fault, errors, affinity, max_age_s, sensor_clock,
         h_release=None, joint_names=None, mt_release=None):
    position = None
    try:
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
        pin_cpu("estimator")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        engine = SensorEngine(directory)
        # Exercise stationary completion and continuing AHRS before readiness.
        engine.calibrate()
        for i in range(CALIBRATION_SAMPLES + 20):
            engine.step(
                SensorSample(
                    i * SAMPLE_DT, time.monotonic(), np.zeros(29), np.zeros(29), np.zeros(3), np.array([0.0, 0.0, 9.81])
                )
            )
        engine = SensorEngine(directory, calibration_samples=MT_REST if mt_release else CALIBRATION_SAMPLES)
        if h_release:
            position = HFeedback(h_release, joint_names, max_age_s)
        elif mt_release:
            position = MTFeedback(mt_release, joint_names, max_age_s)
        gc.collect()
        gc.disable()
        resampler = SensorResampler(NATIVE_RATES_HZ, variable_rate=sensor_clock == DDS_SOURCE_CLOCK)
        epoch, reset_after = 0, -float("inf")
        durations = deque(maxlen=4096)
        maximum, samples, overruns = 0.0, 0, 0
        started.set()
        while not stop.is_set():
            try:
                sample = raw.get(timeout=0.05)
            except queue.Empty:
                continue
            while True:
                try:
                    epoch, reset_after = commands.get_nowait()
                    engine.calibrate()
                    if position is not None:
                        position.reset()
                except queue.Empty:
                    break
            for current in resampler.push(sample):
                if current.received_at < reset_after:
                    continue
                if time.monotonic() - current.received_at > max_age_s:
                    raise EstimatorFault(
                        f"Heading sensor processing backlog exceeded {1000 * max_age_s:g}ms "
                        f"(samples={samples}, max_compute={maximum:.6f}s)"
                    )
                began = time.monotonic()
                result = engine.step(current)
                if position is not None:
                    feedback = position.step(current, result)
                duration = time.monotonic() - began
                samples += 1
                overruns += int(duration > SAMPLE_DT)
                maximum = max(maximum, duration)
                durations.append(duration)
                result.update(
                    epoch=epoch,
                    processed_at=time.monotonic(),
                    compute_s=duration,
                    compute_max_s=maximum,
                    samples=samples,
                    overruns=overruns,
                    compute_p99_s=float(np.percentile(durations, 99)),
                )
                payload = [result[key] for key in HEADER]
                for key, _, _ in ARRAYS:
                    payload.extend(result[key].ravel())
                if position is not None:
                    payload.extend(feedback)
                with shared.get_lock():
                    shared[:] = payload
    except KeyboardInterrupt:
        stop.set()
        started.set()
    except BaseException as exc:
        try:
            errors.put_nowait(str(exc))
        except queue.Full:
            pass
        fault.set()
        started.set()
    finally:
        if position is not None:
            position.close()


class EstimatorProcess:
    def __init__(self, directory=None, *, affinity=None, max_age_s=0.02, sensor_clock="tick",
                 h_release=None, joint_names=None, mt_release=None):
        if h_release is not None and mt_release is not None:
            raise EstimatorFault("Select a single position estimator")
        if h_release == "" or mt_release == "":
            raise EstimatorFault("Missing position release path")
        self.h_enabled = h_release is not None
        self.position_source = "h" if self.h_enabled else "mt" if mt_release is not None else None
        if self.position_source:
            if joint_names is None or len(joint_names) != 29 or len(set(joint_names)) != 29:
                raise EstimatorFault("Position feedback requires 29 distinct joint names in sensor packet order")
            joint_names = tuple(joint_names)
        context = mp.get_context("spawn")
        self.max_age_s = max_age_s
        self.raw, self.commands, self.errors = (
            context.Queue(RAW_SENSOR_BUFFER_CAPACITY), context.Queue(8), context.Queue(1)
        )
        width = {"h": len(UNAVAILABLE), "mt": len(MT_UNAVAILABLE), None: 0}
        self.shared = context.Array("d", SNAPSHOT_SIZE + width[self.position_source])
        self.started, self.stop, self.fault = (context.Event() for _ in range(3))
        self.epoch = 0
        self._error = None
        self._closed = False
        self.process = context.Process(
            target=_run,
            args=(
                directory,
                self.raw,
                self.commands,
                self.shared,
                self.started,
                self.stop,
                self.fault,
                self.errors,
                affinity,
                self.max_age_s,
                sensor_clock,
                h_release,
                joint_names,
                mt_release,
            ),
            daemon=True,
            name="HeadingAHRS",
        )
        try:
            self.process.start()
            if not self.started.wait(20):
                raise EstimatorFault("Heading AHRS startup timeout")
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        if self._closed:
            raise EstimatorFault("Heading AHRS is closed")
        if self.fault.is_set() or not self.process.is_alive():
            if self._error is None:
                try:
                    self._error = self.errors.get(timeout=0.001)
                except queue.Empty:
                    self._error = "Heading AHRS worker exited"
            raise EstimatorFault(self._error)

    def submit(self, sample):
        self.check()
        try:
            self.raw.put_nowait(sample)
        except queue.Full as exc:
            self.fault.set()
            self._error = f"Heading raw sensor buffer overflow (capacity={RAW_SENSOR_BUFFER_CAPACITY})"
            raise EstimatorFault(self._error) from exc

    def calibrate(self):
        self.check()
        self.epoch += 1
        try:
            self.commands.put_nowait((self.epoch, time.monotonic()))
        except queue.Full as exc:
            self.fault.set()
            self._error = "Heading calibration command buffer overflow"
            raise EstimatorFault(self._error) from exc
        return self.epoch

    def latest(self, *, require_fresh=False, clock=time.monotonic):
        self.check()
        with self.shared.get_lock():
            values = np.asarray(self.shared[:])
        result = dict(zip(HEADER, values[: len(HEADER)], strict=True))
        if not result["samples"]:
            if require_fresh:
                raise EstimatorFault("No Heading sensor estimate")
            return None
        for key in ("epoch", "count", "samples", "overruns"):
            result[key] = int(result[key])
        for key in ("ready", "calibration_active"):
            result[key] = bool(result[key])
        offset = len(HEADER)
        for key, size, shape in ARRAYS:
            result[key] = values[offset : offset + size].reshape(shape).copy()
            offset += size
        result["age_s"] = clock() - result["received_at"]
        fresh = 0 <= result["age_s"] <= self.max_age_s
        source = getattr(self, "position_source", None)
        if source:
            valid, status, lost, *xyv = values[offset:]
            current = result["ready"] and result["epoch"] == self.epoch and fresh
            usable = bool(current and valid and np.isfinite(xyv).all())
            result.update(
                position_source=source, position_valid=usable,
                position_status=int(status) if current else -1,
                position_lost=int(lost) if current else 0,
                position_xy=np.array(xyv[:2]) if usable else None,
                position_vxy=np.array(xyv[2:4]) if usable else None,
                position_yaw=xyv[4] if usable and source == "mt" else None,
                position_fault=bool(current and source == "h" and status == 2),
            )
            if source == "h":
                for key in ("valid", "status", "lost", "xy", "vxy"):
                    result["h_" + key] = result["position_" + key]
        if require_fresh and not fresh:
            raise EstimatorFault(f"Heading AHRS estimate stale: {result['age_s']:.4f}s")
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        for item in (self.raw, self.commands, self.errors):
            item.cancel_join_thread()
            item.close()
