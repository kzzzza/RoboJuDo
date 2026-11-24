"""V8 pelvis AHRS equivalence, stationary calibration and stream/process guards."""

import queue
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from robojudo.environment.utils.g1_dds import G1DdsError, G1SourceClock
from robojudo.estimation.sensor_stream import EstimatorFault, SensorResampler, SensorSample
from robojudo.estimation.v8_math import ahrs, matrix, stationary_initialization
from robojudo.estimation.v8_sensor import (
    ARRAYS,
    HEADER,
    IMU_OFFSET,
    NATIVE_RATES_HZ,
    RAW_SENSOR_BUFFER_CAPACITY,
    SNAPSHOT_SIZE,
    EstimatorProcess,
    SensorEngine,
)

ARCHIVE = Path("/home/kz/下载/ufo-ac-abc.zip")


def sample(t, gyro=None, force=None, dq=0.0):
    return SensorSample(
        t,
        time.monotonic(),
        np.zeros(29),
        np.full(29, dq),
        np.zeros(3) if gyro is None else np.asarray(gyro, dtype=np.float64),
        np.array([0.0, 0.0, 9.81]) if force is None else np.asarray(force, dtype=np.float64),
    )


@pytest.fixture(scope="module")
def supplied_math():
    if not ARCHIVE.exists():
        pytest.skip("User V8 archive is unavailable")
    # These two reviewed modules contain only math/class definitions. Do not run
    # the package's smoke program or hardware examples during a unit test.
    model = types.ModuleType("_test_v8_model")
    control = types.ModuleType("_test_v8_control")
    with zipfile.ZipFile(ARCHIVE) as z:
        exec(compile(z.read("ufo-ac-abc/model.py"), "v8-package/model.py", "exec"), model.__dict__)
        previous = sys.modules.get("model")
        try:
            sys.modules["model"] = model
            exec(compile(z.read("ufo-ac-abc/control.py"), "v8-package/control.py", "exec"), control.__dict__)
        finally:
            if previous is None:
                sys.modules.pop("model", None)
            else:
                sys.modules["model"] = previous
    return control


def test_math_matches_package_initialization_and_ticks(supplied_math):
    force = torch.tensor([[0.3, -0.2, 9.81]], dtype=torch.float32)
    ours = stationary_initialization(force)
    reference = supplied_math.stationary_initialization(force)
    torch.testing.assert_close(ours, reference, atol=0, rtol=0)
    for i in range(400):
        gyro = torch.tensor([[0.01 * np.sin(i * 0.01), 0.02, 0.1]], dtype=torch.float32)
        measured = torch.tensor([[0.2 * np.cos(i * 0.005), -0.1, 9.81]], dtype=torch.float32)
        ours = ahrs(ours, gyro, measured)
        reference = supplied_math.ahrs(reference, gyro, measured)
    torch.testing.assert_close(ours, reference, atol=0, rtol=0)
    np.testing.assert_allclose(matrix(ours)[0].numpy().T @ matrix(ours)[0].numpy(), np.eye(3), atol=2e-6)


def test_no_calibration_before_b_and_consecutive_200_samples():
    engine = SensorEngine(imu_offset=np.zeros(3))
    for i in range(250):
        result = engine.step(sample(i * 0.005))
    assert not result["ready"] and result["count"] == 0
    engine.calibrate()
    for i in range(199):
        result = engine.step(sample((250 + i) * 0.005))
    assert not result["ready"] and result["count"] == 199
    result = engine.step(sample(449 * 0.005))
    assert result["ready"] and result["count"] == 200
    # Loss of stationarity after acceptance must not erase the yaw gauge.
    result = engine.step(sample(450 * 0.005, gyro=[0.2, 0, 0], dq=1.0))
    assert result["ready"] and result["count"] == 200


@pytest.mark.parametrize(
    "bad", [dict(gyro=[0.16, 0, 0]), dict(dq=0.6), dict(force=[0, 0, 8.0]), dict(force=[5.0, 0.0, 8.4])]
)
def test_unstable_sample_clears_calibration_run(bad):
    engine = SensorEngine(imu_offset=np.zeros(3))
    engine.calibrate()
    for i in range(150):
        engine.step(sample(i * 0.005))
    assert engine.count == 150
    result = engine.step(sample(0.75, **bad))
    assert result["count"] == 0 and not result["ready"]
    for i in range(199):
        result = engine.step(sample(0.755 + i * 0.005))
    assert not result["ready"]


def test_bias_reset_and_supplied_ahrs_parity(supplied_math):
    engine = SensorEngine(imu_offset=np.zeros(3))
    engine.calibrate()
    bias = np.array([0.01, -0.02, 0.03])
    for i in range(200):
        result = engine.step(sample(i * 0.005, gyro=bias))
    np.testing.assert_allclose(result["bias"], bias, atol=1e-8)
    np.testing.assert_allclose(result["omega"], 0, atol=1e-8)
    reference = supplied_math.stationary_initialization(torch.tensor([[0.0, 0.0, 9.81]]))
    for i in range(100):
        gyro = bias + np.array([0.0, 0.0, 0.2])
        result = engine.step(sample((200 + i) * 0.005, gyro=gyro))
        reference = supplied_math.ahrs(reference, torch.tensor([[0.0, 0.0, 0.2]]), torch.tensor([[0.0, 0.0, 9.81]]))
    np.testing.assert_allclose(result["quaternion"], reference[0].numpy(), atol=2e-7)
    engine.calibrate()
    result = engine.step(sample(4.0, gyro=bias))
    assert result["count"] == 1 and not result["ready"]
    np.testing.assert_allclose(result["bias"], 0)
    assert np.isclose(result["quaternion"][3], 0)


def test_lever_arm_specific_force_removes_angular_terms():
    engine = SensorEngine()
    omega0 = np.array([0.1, 0.2, 0.3])
    alpha = np.array([0.2, -0.1, 0.4])
    omega1 = omega0 + alpha * 0.005
    engine.step(sample(0, gyro=omega0, force=[0, 0, 9.81]))
    pelvis_force = np.array([0.3, -0.4, 9.8])
    measured = pelvis_force + np.cross(alpha, IMU_OFFSET) + np.cross(omega1, np.cross(omega1, IMU_OFFSET))
    result = engine.step(sample(0.005, gyro=omega1, force=measured))
    np.testing.assert_allclose(result["force"], pelvis_force, atol=1e-6)
    np.testing.assert_allclose(result["raw_gyro"], omega1, atol=1e-7)
    np.testing.assert_allclose(result["raw_force"], measured, atol=1e-6)


def test_calibration_bias_does_not_appear_as_centrifugal_acceleration():
    engine = SensorEngine()
    engine.calibrate()
    for i in range(200):
        result = engine.step(sample(i * 0.005, gyro=[0.05, -0.04, 0.03]))
    assert result["ready"]
    np.testing.assert_allclose(result["quaternion"], [1, 0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(result["force"], [0, 0, 9.81], atol=1e-6)


@pytest.mark.parametrize("mean_z,accepted", [(7.99, False), (8.0, True)])
def test_average_force_contract_before_ready(mean_z, accepted):
    engine = SensorEngine(imu_offset=np.zeros(3))
    engine.calibrate()
    bias = np.array([0.04, -0.02, 0.01])
    # Every sample individually passes norm and upright checks, but alternating
    # horizontal acceleration can reduce the mean below Controller.reset's 8m/s².
    x = np.sqrt(9.0**2 - mean_z**2)
    for i in range(200):
        force = np.array([x if i % 2 else -x, 0.0, mean_z])
        assert abs(np.linalg.norm(force) - 9.81) < 1
        assert force[2] / np.linalg.norm(force) > np.cos(np.deg2rad(30))
        result = engine.step(sample(i * 0.005, gyro=bias, force=force))
    assert result["ready"] == accepted
    if accepted:
        np.testing.assert_allclose(result["bias"], bias, atol=1e-8)
    else:
        assert result["count"] == 0 and result["calibration_active"]
        np.testing.assert_allclose(result["bias"], 0)
        # A new fully stationary window, rather than one more old sample, is needed.
        for i in range(199):
            result = engine.step(sample((200 + i) * 0.005, gyro=bias))
        assert not result["ready"] and result["count"] == 199
        assert engine.step(sample(399 * 0.005, gyro=bias))["ready"]


def test_alternating_tilted_low_force_does_not_calibrate():
    engine = SensorEngine(imu_offset=np.zeros(3))
    engine.calibrate()
    angle = np.deg2rad(29.5)
    for i in range(200):
        force = 8.82 * np.array([np.sin(angle) * (1 if i % 2 else -1), 0.0, np.cos(angle)])
        result = engine.step(sample(i * 0.005, force=force))
    assert not result["ready"] and result["count"] == 0


@pytest.mark.parametrize("native_dt", [0.001, 0.002, 0.005])
def test_native_stream_reaches_same_ahrs_sequence(native_dt):
    stream = SensorResampler(NATIVE_RATES_HZ)
    engine = SensorEngine(imu_offset=np.zeros(3))
    engine.calibrate()
    count = 0
    for i in range(round(1.2 / native_dt)):
        for resampled in stream.push(sample(i * native_dt)):
            result = engine.step(resampled)
            count += 1
    assert result["ready"] and 239 <= count <= 240
    np.testing.assert_allclose(result["quaternion"], [1, 0, 0, 0], atol=1e-8)


@pytest.mark.parametrize("timestamp", [0.0, 0.001, 0.003])
def test_1000hz_stream_rejects_out_of_order_duplicate_or_missing_raw_frame(timestamp):
    stream = SensorResampler(NATIVE_RATES_HZ)
    assert len(stream.push(sample(0))) == 1
    assert stream.push(sample(0.001)) == []
    with pytest.raises(EstimatorFault, match="expected 0.001000s"):
        stream.push(sample(timestamp))


def test_dds_source_clock_resamples_coarse_tick_repeats_without_skipping_data():
    clock = G1SourceClock()
    stream = SensorResampler(variable_rate=True)
    rows = []
    for index in range(250):
        source_ns = index * 960_000 + 80_000 * (index % 2)
        info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
        tick = (0xFFFFFFFC + index * 24 // 25) & 0xFFFFFFFF
        now = 100 + source_ns * 1e-9 + (0.02 if index else 0)
        timestamp, received_at = clock.observe(info, tick, now)
        np.testing.assert_allclose(received_at, 100 + timestamp, rtol=0, atol=1e-12)
        frame = sample(timestamp, dq=timestamp)
        rows.extend(stream.push(frame))
    assert clock.repeated_ticks == 10
    np.testing.assert_allclose(np.diff([row.timestamp for row in rows]), 0.005, atol=1e-12)
    np.testing.assert_allclose([row.dq[0] for row in rows], [row.timestamp for row in rows], atol=1e-12)


@pytest.mark.parametrize(
    "offset,writer,tick,reason",
    [
        (0, 1, 8, "interval"),
        (-1, 1, 8, "interval"),
        (960_000, 2, 8, "publisher"),
        (960_000, 1, 6, "tick"),
    ],
)
def test_dds_source_clock_rejects_duplicates_or_changed_source(offset, writer, tick, reason):
    clock = G1SourceClock()
    clock.observe(types.SimpleNamespace(source_timestamp=100_000_000, publication_handle=1), 7, 100)
    with pytest.raises(G1DdsError, match=reason):
        clock.observe(types.SimpleNamespace(source_timestamp=100_000_000 + offset, publication_handle=writer), tick, 100.002)


def test_dds_source_clock_rejects_cadence_change():
    clock = G1SourceClock()
    for index in range(25):
        source_ns = 100_000_000 + index * 960_000 + (400_000 if index == 24 else 0)
        info = types.SimpleNamespace(source_timestamp=source_ns, publication_handle=1)
        clock.observe(info, index * 24 // 25, 100 + index * 0.00096)
    overdue = types.SimpleNamespace(source_timestamp=124_950_000, publication_handle=1)
    with pytest.raises(G1DdsError, match="cadence lost"):
        clock.observe(overdue, 24, 100.025)


def test_dds_source_clock_accepts_observed_24_667ms_window():
    clock = G1SourceClock()
    for index in range(26):
        source_ns = index * 960_000 + (667_000 if index == 25 else 0)
        info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
        clock.observe(info, source_ns // 1_000_000, 100 + source_ns * 1e-9)


def test_dds_source_clock_accepts_three_ms_forward_tick_with_continuous_dds():
    clock = G1SourceClock()
    stream = SensorResampler(variable_rate=True)
    rows = []
    for index in range(100):
        source_ns = index * 960_000 + (200_000 if index % 2 else 0)
        # A brief device counter catch-up is distinct from reversed time.
        tick = index * 24 // 25 + (2 if index >= 30 else 0)
        info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
        timestamp, received_at = clock.observe(info, tick, 100 + source_ns * 1e-9)
        frame = sample(timestamp, dq=timestamp)
        rows.extend(stream.push(frame))
    assert clock.forward_tick_jumps == 1 and clock.max_tick_step == 3
    assert clock.max_tick_window_error_ns == 2_200_000
    np.testing.assert_allclose(np.diff([row.timestamp for row in rows]), .005, atol=1e-12)
    np.testing.assert_allclose([row.dq[0] for row in rows], [row.timestamp for row in rows], atol=1e-12)


@pytest.mark.parametrize("mode", ["frozen", "jump"])
def test_dds_source_clock_rejects_large_tick_window_disagreement(mode):
    clock = G1SourceClock()
    with pytest.raises(G1DdsError, match="disagrees with the device"):
        for index in range(60):
            source_ns = index * 960_000
            tick = 0 if mode == "frozen" else index * 24 // 25 + (10 if index >= 30 else 0)
            info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
            clock.observe(info, tick, 100 + source_ns * 1e-9)


@pytest.mark.parametrize("jitter_ns", [345_000, -300_000])
def test_dds_publication_jitter_reaches_resampler_without_per_packet_bounds(jitter_ns):
    clock = G1SourceClock()
    stream = SensorResampler(variable_rate=True)
    rows = []
    for index in range(80):
        jitter = -jitter_ns if index == 29 else jitter_ns if index == 30 else 0
        source_ns = index * 960_000 + jitter
        info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
        timestamp, received_at = clock.observe(info, source_ns // 1_000_000, 100 + source_ns * 1e-9)
        rows.extend(stream.push(sample(timestamp, dq=timestamp)))
    # Includes a 1.650ms or 0.360ms interval; no sample is dropped on that basis.
    np.testing.assert_allclose(np.diff([row.timestamp for row in rows]), 0.005, atol=1e-12)
    np.testing.assert_allclose([row.dq[0] for row in rows], [row.timestamp for row in rows], atol=1e-12)


@pytest.mark.parametrize("timestamp", [0.0, -0.001])
def test_variable_rate_resampler_still_rejects_repeated_or_reversed_time(timestamp):
    stream = SensorResampler(variable_rate=True)
    stream.push(sample(0.0))
    with pytest.raises(EstimatorFault, match="Repeated/out-of-order"):
        stream.push(sample(timestamp))


def test_dds_source_clock_detects_missing_packet_at_window_check():
    clock = G1SourceClock()
    with pytest.raises(G1DdsError, match="cadence lost"):
        for index in range(27):
            if index == 10:
                continue
            source_ns = index * 960_000
            info = types.SimpleNamespace(source_timestamp=100_000_000 + source_ns, publication_handle=1)
            clock.observe(info, source_ns // 1_000_000, 100 + source_ns * 1e-9)


@pytest.mark.parametrize("timestamp", [0, 0.003, 0.01])
def test_missing_or_repeated_engine_timestamp_is_rejected(timestamp):
    engine = SensorEngine()
    engine.step(sample(0))
    with pytest.raises(EstimatorFault):
        engine.step(sample(timestamp))


def test_nonfinite_and_bad_extrinsics_are_rejected():
    with pytest.raises(EstimatorFault):
        SensorEngine(imu_rotation=np.zeros((3, 3)))
    engine = SensorEngine()
    with pytest.raises(EstimatorFault):
        engine.step(sample(0, gyro=[np.nan, 0, 0]))


@pytest.mark.parametrize("max_age_s", [0.02, 0.1, 0.15])
def test_shared_snapshot_age_and_raw_buffer_overflow(max_age_s):
    process = EstimatorProcess.__new__(EstimatorProcess)
    process.max_age_s = max_age_s
    process.check = lambda: None
    process.raw = queue.Queue(1)
    process.raw.put(sample(0))
    process.fault = threading.Event()
    with pytest.raises(EstimatorFault, match="overflow"):
        process.submit(sample(0.005))
    assert process.fault.is_set()

    class Shared:
        values = np.zeros(SNAPSHOT_SIZE)

        def get_lock(self):
            return threading.Lock()

        def __getitem__(self, item):
            return self.values[item]

    process.shared = Shared()
    process.shared.values[HEADER.index("samples")] = 1
    process.shared.values[HEADER.index("received_at")] = 10.0
    process.shared.values[HEADER.index("ready")] = 1
    assert process.latest(clock=lambda: 10 + max_age_s - 0.001, require_fresh=True)["ready"]
    with pytest.raises(EstimatorFault, match="stale"):
        process.latest(clock=lambda: 10 + max_age_s + 0.001, require_fresh=True)
    assert SNAPSHOT_SIZE == len(HEADER) + sum(size for _, size, _ in ARRAYS)


def test_raw_queue_absorbs_burst_beyond_128_without_dropping_or_reordering():
    process = EstimatorProcess.__new__(EstimatorProcess)
    process.check = lambda: None
    process.raw = queue.Queue(RAW_SENSOR_BUFFER_CAPACITY)
    process.fault = threading.Event()
    frames = [sample(i * 0.00096) for i in range(256)]
    for frame in frames:
        process.submit(frame)
    assert not process.fault.is_set()
    for frame in frames:
        assert process.raw.get_nowait() is frame
    assert process.raw.empty()
    for i in range(RAW_SENSOR_BUFFER_CAPACITY):
        process.submit(sample(i * 0.00096))
    with pytest.raises(EstimatorFault, match=f"overflow.*capacity={RAW_SENSOR_BUFFER_CAPACITY}"):
        process.submit(sample(RAW_SENSOR_BUFFER_CAPACITY * 0.00096))
    assert process.fault.is_set()
