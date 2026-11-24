"""Read-only, timestamped G1 telemetry using the official SDK's HG messages."""

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np


class G1DdsError(RuntimeError):
    """A latched control fault or unavailable/faulty G1 feedback."""


DDS_SOURCE_CLOCK = "dds-source"
DDS_SOURCE_WINDOW = 25
DDS_SOURCE_WINDOW_NS = 24_000_000
DDS_SOURCE_WINDOW_TOLERANCE_NS = 900_000
DDS_TICK_WINDOW_TOLERANCE_NS = 5_000_000


class G1SourceClock:
    """Validate the observed 25 writes per 24 ms G1 DDS stream."""

    def __init__(self):
        self.writer = None
        self.first_ns = None
        self.offset = None
        self.repeated_ticks = 0
        self.forward_tick_jumps = 0
        self.max_tick_step = 0
        self.max_tick_window_error_ns = 0
        self._window = deque(maxlen=DDS_SOURCE_WINDOW)

    def observe(self, info, tick, received_at):
        source_ns = getattr(info, "source_timestamp", 0)
        writer = getattr(info, "publication_handle", 0)
        if source_ns <= 0 or not writer:
            raise G1DdsError("G1 lowstate lacks DDS source time or publisher identity")
        if self.writer is None:
            self.writer, self.first_ns = writer, source_ns
        elif writer != self.writer:
            raise G1DdsError("G1 lowstate DDS publisher changed")
        if self._window:
            previous_ns, previous_tick = self._window[-1]
            interval = source_ns - previous_ns
            # DDS publication jitter is not a fixed native sampling interval.
            # Keep ordering and window cadence checks, without per-packet bounds.
            if interval <= 0:
                raise G1DdsError(f"G1 DDS source interval must be positive: {interval / 1e6:.3f}ms")
            tick_step = (tick - previous_tick) & 0xFFFFFFFF
            # This coarse millisecond counter can advance by 3ms while DDS
            # publication time remains continuous. It is not the resampling
            # clock in this mode. Preserve wrap-aware reversal detection.
            if tick_step >= 0x80000000:
                raise G1DdsError(f"G1 coarse tick went backwards: step={tick_step}")
            self.repeated_ticks += int(tick_step == 0)
            self.forward_tick_jumps += int(tick_step > 2)
            self.max_tick_step = max(self.max_tick_step, tick_step)
        if len(self._window) == DDS_SOURCE_WINDOW:
            oldest_ns, oldest_tick = self._window[0]
            span = source_ns - oldest_ns
            if abs(span - DDS_SOURCE_WINDOW_NS) > DDS_SOURCE_WINDOW_TOLERANCE_NS:
                raise G1DdsError(f"G1 DDS source cadence lost: 25 intervals span {span / 1e6:.3f}ms")
            ticks = (tick - oldest_tick) & 0xFFFFFFFF
            tick_error = abs(ticks * 1_000_000 - span)
            self.max_tick_window_error_ns = max(self.max_tick_window_error_ns, tick_error)
            if tick_error > DDS_TICK_WINDOW_TOLERANCE_NS:
                raise G1DdsError(
                    "G1 DDS source cadence disagrees with the device millisecond tick: "
                    f"error={tick_error / 1e6:.3f}ms > {DDS_TICK_WINDOW_TOLERANCE_NS / 1e6:g}ms"
                )
        self._window.append((source_ns, tick))
        relative_s = (source_ns - self.first_ns) * 1e-9
        # Use the least-delayed observation to age queued data on the host's
        # monotonic clock without assuming the robot and PC wall times agree.
        offset = received_at - relative_s
        self.offset = offset if self.offset is None else min(self.offset, offset)
        return relative_s, min(received_at, self.offset + relative_s)


@dataclass(frozen=True)
class G1Snapshot:
    tick: int
    mode_machine: int
    received_at: float
    q: np.ndarray
    dq: np.ndarray
    quaternion: np.ndarray
    gyroscope: np.ndarray
    remote: bytes
    accelerometer: np.ndarray | None = None
    sensor_time: float | None = None


class G1StateReader:
    """Never publishes commands or switches the robot's motion mode.

    mode_machine 2 is the legacy 29DOF ID, 5 the unlocked rev_1_0 ID.
    Newer hardware variants, locked-waist/23DOF/unknown machines are
    deliberately rejected until their model/actuator parameters are checked.
    """

    def __init__(self, net_if, *, domain_id=0, feedback_timeout_s=0.1,
                 topic="rt/lowstate", clock=time.monotonic, preserve_sensors=False, sensor_clock="tick"):
        if not net_if:
            raise ValueError("An explicit G1 network interface is required")
        if sensor_clock not in ("tick", DDS_SOURCE_CLOCK) or (sensor_clock == DDS_SOURCE_CLOCK and not preserve_sensors):
            raise ValueError("DDS source timing requires a raw G1 sensor stream")
        from unitree_sdk2py.core.channel import ChannelFactory, ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.clock = clock
        self.preserve_sensors = preserve_sensors
        self._source_clock = G1SourceClock() if sensor_clock == DDS_SOURCE_CLOCK else None
        self.sensor_callback = None
        self.feedback_timeout_s = feedback_timeout_s
        self._condition = threading.Condition()
        self._snapshot = None
        self._progress = 0
        self._closed = False
        self._fatal = None
        self.sensor_stream_fault = None
        self._stats = dict(accepted=0, crc_errors=0, old_ticks=0, invalid_states=0)
        self._crc = CRC()
        ChannelFactoryInitialize(domain_id, net_if)
        self._subscriber = None
        self._buffered_channel = None
        try:
            if self._source_clock is not None:
                from cyclonedds.qos import Policy, Qos

                self._buffered_channel = ChannelFactory().CreateChannel(topic, LowState_)
                self._buffered_channel.SetReader(Qos(Policy.History.KeepLast(128)), self._receive, 128)
            else:
                self._subscriber = ChannelSubscriber(topic, LowState_)
                self._subscriber.Init(self._receive, 128 if preserve_sensors else 1)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _array(value, size):
        result = np.asarray(value, dtype=np.float64).copy()
        if result.shape != (size,) or not np.isfinite(result).all():
            raise ValueError(f"Expected {size} finite feedback values")
        result.setflags(write=False)
        return result

    def _receive(self, msg):
        with self._condition:
            if self._closed or self._fatal:
                return
            if self._source_clock is not None and self.sensor_stream_fault:
                return
            try:
                if self._crc.Crc(msg) != msg.crc:
                    self._stats["crc_errors"] += 1
                    if self.preserve_sensors and self.sensor_stream_fault is None:
                        self.sensor_stream_fault = f"CRC error in G1 lowstate: tick={msg.tick}"
                        self._condition.notify_all()
                    return
                if msg.mode_machine not in (2, 5):
                    raise ValueError(f"Expected unlocked 29DOF G1, mode_machine={msg.mode_machine}")
                if msg.mode_pr != 0:
                    raise ValueError("G1 feedback must be in PR mode")
                if self._snapshot and msg.mode_machine != self._snapshot.mode_machine:
                    raise ValueError("G1 machine type changed during the session")
                tick = int(msg.tick)
                if self._snapshot and self._source_clock is None:
                    delta = (tick - self._snapshot.tick) & 0xFFFFFFFF
                    if not 0 < delta < 0x80000000:
                        self._stats["old_ticks"] += 1
                        if self.preserve_sensors and self.sensor_stream_fault is None:
                            kind = "Repeated" if delta == 0 else "Out-of-order"
                            self.sensor_stream_fault = (
                                f"{kind} G1 lowstate tick: received={tick}, previous={self._snapshot.tick}"
                            )
                            self._condition.notify_all()
                        return
                q = self._array([m.q for m in msg.motor_state[:29]], 29)
                dq = self._array([m.dq for m in msg.motor_state[:29]], 29)
                quat = self._array(msg.imu_state.quaternion, 4)
                if abs(np.linalg.norm(quat) - 1.0) > 0.05:
                    raise ValueError("Invalid G1 IMU quaternion norm")
                gyro = self._array(msg.imu_state.gyroscope, 3)
                remote = bytes(msg.wireless_remote)
                if len(remote) != 40:
                    raise ValueError("Expected 40 remote-control bytes")
                if any(m.motorstate for m in msg.motor_state[:29]):
                    raise ValueError("G1 reports a joint motor fault")
                acceleration = self._array(msg.imu_state.accelerometer, 3) if self.preserve_sensors else None
                received_at, sensor_time = self.clock(), None
                if self._source_clock is not None:
                    try:
                        sensor_time, received_at = self._source_clock.observe(
                            getattr(msg, "sample_info", None), tick, received_at
                        )
                    except G1DdsError as exc:
                        self.sensor_stream_fault = str(exc)
                        self._condition.notify_all()
                        return
                self._snapshot = G1Snapshot(
                    tick, int(msg.mode_machine), received_at, q, dq, quat, gyro, remote, acceleration, sensor_time
                )
                self._progress += 1
                self._stats["accepted"] += 1
                if self.sensor_callback is not None and self.sensor_stream_fault is None:
                    self.sensor_callback(self._snapshot)
            except Exception as exc:
                self._fatal = str(exc)
                self._stats["invalid_states"] += 1
            self._condition.notify_all()

    def latest(self):
        with self._condition:
            if self._closed:
                raise G1DdsError("G1 telemetry reader is closed")
            if self._fatal:
                raise G1DdsError(self._fatal)
            if self._snapshot is None or self._progress < 2:
                raise G1DdsError("Waiting for advancing G1 lowstate ticks")
            age = self.clock() - self._snapshot.received_at
            if age > self.feedback_timeout_s:
                raise G1DdsError(f"G1 lowstate stale: {age:.3f}s > {self.feedback_timeout_s:.3f}s")
            return self._snapshot

    def wait(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._closed:
                    raise G1DdsError("G1 telemetry reader is closed")
                if self._fatal:
                    raise G1DdsError(self._fatal)
                if self._source_clock is not None and self.sensor_stream_fault:
                    raise G1DdsError(self.sensor_stream_fault)
                try:
                    if self._source_clock is not None and self._progress <= DDS_SOURCE_WINDOW:
                        raise G1DdsError("Waiting for a complete G1 DDS source-clock window")
                    return self.latest()
                except G1DdsError:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise G1DdsError("G1 lowstate connection timed out; check interface and DDS discovery")
                    self._condition.wait(min(remaining, 0.02))

    def metrics(self):
        with self._condition:
            result = {**self._stats, "feedback_fault": self._fatal}
            if self.preserve_sensors:
                result["sensor_stream_fault"] = self.sensor_stream_fault
            if self._source_clock is not None:
                result["coarse_tick_repeats"] = self._source_clock.repeated_ticks
                result["coarse_tick_forward_jumps"] = self._source_clock.forward_tick_jumps
                result["coarse_tick_step_max"] = self._source_clock.max_tick_step
                result["coarse_tick_window_error_max_ms"] = self._source_clock.max_tick_window_error_ns / 1e6
            return result

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        if getattr(self, "_subscriber", None) is not None:
            self._subscriber.Close()
        if getattr(self, "_buffered_channel", None) is not None:
            self._buffered_channel.CloseReader()
