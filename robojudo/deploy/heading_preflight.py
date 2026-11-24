"""Heading-policy budget/model checks and strictly subscriber-only G1 preflight."""

import argparse
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from robojudo.config.config_manager import ConfigManager
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.environment.utils.g1_dds import DDS_SOURCE_CLOCK, DDS_SOURCE_WINDOW, DDS_SOURCE_WINDOW_NS
from robojudo.estimation.sensor_stream import DeviceTickClock, SensorSample
from robojudo.estimation.v8_sensor import (
    CALIBRATION_SAMPLES,
    NATIVE_RATES_HZ,
    RAW_SENSOR_BUFFER_CAPACITY,
    EstimatorProcess,
)
from robojudo.policy.ufo_v8_policy import UfoV8Policy
from robojudo.video.cpu_affinity import pin_cpu
from robojudo.video.model_assets import load_root_head
from robojudo.video.v8_assets import V8_DIR, actor_worker_cpu, policy_identity

PROTOCOL = "ufo_v8_heading_v1"
GATE_PATH = V8_DIR / "real_readiness.json"
STARTUP_ATTEMPTS = 3
TRANSIENT_TIMING_ERRORS = (
    "V8 preflight estimator data stale:",
    "V8 AHRS estimate stale:",
    "V8 sensor processing backlog exceeded ",
    "V8 raw sensor buffer overflow",
    "G1 lowstate stale:",
)


def _diagnostics(snapshot, last_raw):
    """Diagnostic timestamps stay explicit; these are never Actor inputs."""
    if snapshot is None:
        return {"calibrated": False, "calibration_samples": 0}
    result = {
        key: snapshot[key]
        for key in (
            "epoch",
            "ready",
            "count",
            "timestamp",
            "received_at",
            "processed_at",
            "gyro_norm",
            "dq_max",
            "force_norm",
            "upright",
            "calibration_active",
        )
        if key in snapshot
    }
    result["calibrated"] = bool(snapshot["ready"])
    result["calibration_samples"] = int(snapshot["count"])
    result["bias_rad_s"] = np.asarray(snapshot["bias"]).tolist()
    result["compensated_gyro_rad_s"] = np.asarray(snapshot["omega"]).tolist()
    result["compensated_specific_force_m_s2"] = np.asarray(snapshot["force"]).tolist()
    result["pelvis_quaternion_wxyz"] = np.asarray(snapshot["quaternion"]).tolist()
    if "raw_gyro" in snapshot and "raw_force" in snapshot:
        result["raw_gyro_rad_s"] = np.asarray(snapshot["raw_gyro"]).tolist()
        result["raw_specific_force_m_s2"] = np.asarray(snapshot["raw_force"]).tolist()
    elif last_raw is not None:
        # Kept separately when the estimator's shared snapshot omits raw IMU.
        result["latest_raw"] = dict(
            timestamp=last_raw.timestamp,
            received_at=last_raw.received_at,
            gyro_rad_s=np.asarray(last_raw.gyro).tolist(),
            specific_force_m_s2=np.asarray(last_raw.force).tolist(),
        )
    return result


def run_checks(
    seconds=10.0,
    net_if=None,
    policy_path=None,
    domain=0,
    *,
    latent_variant="tcn-gru",
    sensor_clock="tick",
    policy_version="v8",
):
    """Load models, calibrate a fresh AHRS epoch and measure 200/50Hz CPU loops.

    No Environment, Controller, LowCmd publisher or motion-mode client is created.
    The optional real path only subscribes to lowstate; the default is synthetic.
    """
    from robojudo.deploy.models import CONTROL_MODELS
    from robojudo.policy import policy_registry

    model = CONTROL_MODELS[policy_version]
    assets = model.assets()
    protocol = getattr(assets, "PROTOCOL", PROTOCOL)
    label = "V8" if policy_version == "v8" else policy_version
    if seconds < 5:
        raise ValueError(f"{label} preflight requires at least five seconds")
    if latent_variant not in ("tcn-gru", "tram"):
        raise ValueError(f"{label} requires tcn-gru or tram references")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    estimator = reader = thread = None
    stop = threading.Event()
    errors, samples, actor_s, ages = [], [], [], []
    latest_raw = None
    gc_enabled = gc.isenabled()
    started = time.monotonic()
    try:
        torch.set_num_threads(1)
        control_cpu = pin_cpu("control")
        cfg = ConfigManager("g1_ufo_video_real_workstation" + model.config_suffix).get_cfg()
        cfg.policy.actor_worker_cpu = actor_worker_cpu(affinity)
        if policy_path is not None:
            cfg.policy.policy_path = str(assets.resolve_policy(policy_path, cfg.policy.model_dir))
        identity_fn = policy_identity if policy_version == "v8" else assets.policy_identity
        identity = identity_fn(cfg.policy.model_dir, cfg.policy.policy_path)
        policy_class = UfoV8Policy if policy_version == "v8" else policy_registry.get(model.policy_type)
        policy = policy_class(cfg.policy)
        if latent_variant == "tcn-gru":
            load_root_head("cpu")
        # The workstation launcher checks the TRAM vision runtime separately.
        warm = np.zeros(721, np.float32)
        warm[-256] = 16.0
        for _ in range(20):
            policy.get_action(warm)
        estimator = EstimatorProcess(
            cfg.policy.model_dir,
            affinity=affinity,
            max_age_s=cfg.estimate_timeout_s,
            sensor_clock=sensor_clock,
        )
        clock = DeviceTickClock()
        motor_indices = np.array([G1_29DoF().joint_names.index(name) for name in policy.manifest["joint_names"]])

        def receive(snapshot):
            nonlocal latest_raw
            try:
                timestamp = snapshot.sensor_time if snapshot.sensor_time is not None else clock.convert(snapshot.tick)
                samples.append((timestamp, time.monotonic(), float(np.linalg.norm(snapshot.accelerometer))))
                latest_raw = SensorSample(
                    timestamp,
                    snapshot.received_at,
                    snapshot.q[motor_indices],
                    snapshot.dq[motor_indices],
                    snapshot.gyroscope,
                    snapshot.accelerometer,
                )
                estimator.submit(latest_raw)
            except Exception as exc:
                errors.append(str(exc))
                raise

        def synthetic():
            nonlocal latest_raw
            due, frame = time.monotonic(), 0
            while not stop.is_set():
                now = time.monotonic()
                if now < due:
                    stop.wait(due - now)
                    continue
                try:
                    latest_raw = SensorSample(
                        frame * 0.005,
                        now,
                        np.asarray(policy.default_pos),
                        np.zeros(29),
                        np.zeros(3),
                        np.array([0.0, 0.0, 9.81]),
                    )
                    estimator.submit(latest_raw)
                except Exception as exc:
                    errors.append(str(exc))
                    return
                frame += 1
                due += 0.005

        # Match UfoV8Pipeline: collect before live telemetry,
        # then avoid cyclic-GC pauses starving the DDS/queue feeder threads.
        gc.collect()
        gc.disable()
        if net_if is not None:
            from robojudo.environment.utils.g1_dds import G1StateReader
            from scripts.check_ufo_m0_real import check_host

            check_host(net_if, "unitree_sdk2py")
            reader = G1StateReader(
                net_if,
                domain_id=domain,
                feedback_timeout_s=cfg.env.feedback_timeout_s,
                preserve_sensors=True,
                sensor_clock=sensor_clock,
            )
            with reader._condition:
                reader.sensor_callback = receive
            reader.wait(5.0)
        else:
            thread = threading.Thread(target=synthetic, daemon=True, name="HeadingSyntheticSensors")
            thread.start()
        epoch = estimator.calibrate()
        anchored = False
        source = dict(
            session_id=1,
            frame_id=0,
            sample_time=0.0,
            z=np.r_[16.0, np.zeros(255)].astype(np.float32),
            root_position=np.zeros(3),
            root_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        due = time.monotonic()
        until = due + seconds
        measurement_started = due
        while time.monotonic() < until:
            if reader is not None:
                reader.latest()
                if reader.sensor_stream_fault:
                    raise RuntimeError(reader.sensor_stream_fault)
            if errors:
                raise RuntimeError(errors[0])
            began = time.monotonic()
            snapshot = estimator.latest(require_fresh=False)
            if snapshot is not None:
                if not 0 <= snapshot["age_s"] <= cfg.estimate_timeout_s:
                    raise RuntimeError(f"{label} preflight estimator data stale: {snapshot['age_s']:.4f}s")
                if snapshot["epoch"] == epoch and snapshot["ready"]:
                    if int(snapshot["count"]) < CALIBRATION_SAMPLES:
                        raise RuntimeError(f"{label} AHRS became ready without 200 stationary samples")
                    policy.update_sensor(snapshot)
                    if not anchored:
                        policy.anchor(snapshot, source)
                        anchored = True
                    obs, _ = policy.get_observation(None, {"LatentCtrl": source})
                    policy.get_action(obs)  # No command is sent, so no predicted target is committed to history.
                    ages.append(time.monotonic() - snapshot["received_at"])
                    actor_s.append(time.monotonic() - began)
            due += 0.02
            time.sleep(max(0.0, due - time.monotonic()))
        latest = estimator.latest(require_fresh=True)
        if not anchored or latest["epoch"] != epoch or not latest["ready"]:
            raise RuntimeError(
                f"{label} current-epoch stationary calibration incomplete: {_diagnostics(latest, latest_raw)}"
            )
        if len(actor_s) < max(1, (seconds - 2) * 40) or latest["samples"] < seconds * 180:
            raise RuntimeError(f"Insufficient calibrated control/estimator samples for the {label} budget")
        timing = dict(
            raw_sensor_buffer_capacity=RAW_SENSOR_BUFFER_CAPACITY,
            estimator_compute_p99_s=latest["compute_p99_s"],
            estimator_compute_max_s=latest["compute_max_s"],
            estimator_overruns=latest["overruns"],
            estimator_samples=latest["samples"],
            estimator_p99_scope="last 4096 estimates; counters/maxima cover full run",
            control_compute_p99_s=float(np.percentile(actor_s, 99)),
            control_compute_max_s=max(actor_s),
            estimate_age_max_s=max(ages),
            estimate_timeout_s=cfg.estimate_timeout_s,
            control_cycles=len(actor_s),
            configured_control_hz=50,
            configured_estimator_hz=200,
            measurement_seconds=time.monotonic() - measurement_started,
            elapsed_s=time.monotonic() - started,
        )
        hardware = None
        if net_if is not None:
            with reader._condition:
                reader.sensor_callback = None
                if reader.sensor_stream_fault or errors:
                    raise RuntimeError(reader.sensor_stream_fault or errors[0])
                reader.latest()
                reader_report = reader.metrics()
            raw = np.asarray(samples)
            if len(raw) < seconds * 180:
                raise RuntimeError("Insufficient native G1 lowstate samples")
            dt = np.diff(raw[:, 0])
            period = float(np.median(dt))
            if sensor_clock == DDS_SOURCE_CLOCK:
                native_hz = DDS_SOURCE_WINDOW / (DDS_SOURCE_WINDOW_NS * 1e-9)
                continuous = len(dt) >= DDS_SOURCE_WINDOW and abs(float(dt.mean()) * native_hz - 1) < 0.005
            else:
                native_hz = min(NATIVE_RATES_HZ, key=lambda hz: abs(period - 1 / hz))
                continuous = np.allclose(dt, 1 / native_hz, atol=1e-5, rtol=0)
            host_span = raw[-1, 1] - raw[0, 1]
            ratio = (raw[-1, 0] - raw[0, 0]) / host_span if host_span > 0 else 0.0
            if not continuous or not 0.98 <= ratio <= 1.02:
                raise RuntimeError(f"Unverified {label} device clock/continuity: period={period}, device/host={ratio}")
            force = float(np.median(raw[:, 2]))
            if not 8.81 < force < 10.81:
                raise RuntimeError("Raw G1 specific force must use m/s² with stationary magnitude near 9.81")
            hardware = dict(
                feedback_timeout_s=cfg.env.feedback_timeout_s,
                native_hz=native_hz,
                measured_native_hz=1 / float(dt.mean()),
                sensor_clock=sensor_clock,
                source_clock_verified=sensor_clock == DDS_SOURCE_CLOCK,
                measured_native_period_s=period,
                measured_native_interval_range_s=[float(dt.min()), float(dt.max())],
                tick_unit_s=0.001,
                device_host_ratio=ratio,
                raw_samples=len(raw),
                continuous_samples=True,
                imu_force_median_m_s2=force,
                reader=reader_report,
            )
        passed = bool(
            timing["estimator_compute_p99_s"] < 0.005
            and timing["control_compute_p99_s"] < 0.02
            and timing["estimate_age_max_s"] <= cfg.estimate_timeout_s
            and not errors
        )
        return dict(
            passed=passed,
            protocol=protocol,
            checked_at=time.time(),
            net_if=net_if,
            latent_variant=latent_variant,
            control_cpu=control_cpu,
            actor_threads=policy.actor_threads,
            actor_worker_cpu=policy.actor_worker_cpu,
            policy_identity=identity,
            calibration_epoch=epoch,
            calibration=_diagnostics(latest, latest_raw),
            timing=timing,
            hardware=hardware,
            publisher_created=False,
            motion_mode_released=False,
            robot_actions=False,
            mode="read-only" if net_if is not None else "synthetic",
        )
    finally:
        if gc_enabled:
            gc.enable()
        stop.set()
        if reader is not None:
            with reader._condition:
                reader.sensor_callback = None
            reader.close()
        if thread is not None:
            thread.join(timeout=1)
        if estimator is not None:
            estimator.close()
        if affinity is not None:
            os.sched_setaffinity(0, affinity)


def run_startup_checks(seconds, net_if, policy_path, *, latent_variant, sensor_clock, policy_version="v8"):
    """Restart subscriber-only checks after a transient timing failure.

    Every attempt closes its reader/worker, starts a new calibration and must
    independently pass the full original budgets. Never reuse a failed snapshot
    or combine partial results into a readiness gate.
    """
    from robojudo.deploy.models import CONTROL_MODELS

    protocol = getattr(CONTROL_MODELS[policy_version].assets(), "PROTOCOL", PROTOCOL)
    model_options = {} if policy_version == "v8" else {"policy_version": policy_version}
    label = "V8" if policy_version == "v8" else policy_version
    attempts = []
    for number in range(1, STARTUP_ATTEMPTS + 1):
        try:
            report = run_checks(
                seconds,
                net_if,
                policy_path,
                latent_variant=latent_variant,
                sensor_clock=sensor_clock,
                **model_options,
            )
        except Exception as exc:
            report = dict(
                passed=False,
                protocol=protocol,
                error=str(exc),
                mode="read-only" if net_if is not None else "synthetic",
                publisher_created=False,
                motion_mode_released=False,
                robot_actions=False,
            )
        retryable = False
        if not report["passed"]:
            error = report.get("error") or ""
            retryable = error.startswith((*TRANSIENT_TIMING_ERRORS, f"{label} preflight estimator data stale:"))
            # run_checks returns a failed report (instead of raising) only
            # after measuring the full loop and checking its timing budgets.
            timing = report.get("timing", {})
            if not error and all(
                key in timing
                for key in (
                    "estimator_compute_p99_s",
                    "control_compute_p99_s",
                    "estimate_age_max_s",
                    "estimate_timeout_s",
                )
            ):
                reasons = []
                if timing["estimator_compute_p99_s"] >= 0.005:
                    reasons.append("estimator P99 >= 5ms")
                if timing["control_compute_p99_s"] >= 0.02:
                    reasons.append("control P99 >= 20ms")
                if timing["estimate_age_max_s"] > timing["estimate_timeout_s"]:
                    reasons.append("estimate age exceeds runtime limit")
                if reasons:
                    report["error"] = f"{label} preflight timing budget failed: " + "; ".join(reasons)
                    retryable = True
        attempts.append(
            {
                "attempt": number,
                "passed": report["passed"],
                "error": report.get("error"),
                "retryable_timing_failure": retryable,
                "timing": report.get("timing"),
            }
        )
        if report["passed"] or not retryable or number == STARTUP_ATTEMPTS:
            report["startup_attempts"] = attempts
            return report
        print(
            f"{label} read-only preflight timing interruption ({number}/{STARTUP_ATTEMPTS}): "
            f"{report['error']}; restarting sensors/calibration for a full check. No commands sent.",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(0.25)


def main(policy_version="v8"):
    from robojudo.deploy.models import CONTROL_MODELS

    assets = CONTROL_MODELS[policy_version].assets()
    protocol = getattr(assets, "PROTOCOL", PROTOCOL)
    label = "V8" if policy_version == "v8" else policy_version
    gate_path = GATE_PATH if policy_version == "v8" else assets.MODEL_DIR / "real_readiness.json"
    output_default = V8_DIR if policy_version == "v8" else assets.MODEL_DIR
    model_options = {} if policy_version == "v8" else {"policy_version": policy_version}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy-path", help="Heading checkpoint override; uses the selected model default when omitted"
    )
    parser.add_argument("--net-if")
    parser.add_argument("--latent-variant", choices=("tcn-gru", "tram"), default="tcn-gru")
    parser.add_argument("--sensor-clock", choices=("tick", DDS_SOURCE_CLOCK), default="tick")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", default=str(output_default / "synthetic_preflight.json"))
    args = parser.parse_args()
    if args.seconds < 5 or args.read_only != bool(args.net_if) or (args.sensor_clock != "tick" and not args.read_only):
        parser.error("Use >=5 seconds; real checks require both --read-only and --net-if")
    if args.read_only:
        gate_path.unlink(missing_ok=True)
    try:
        report = run_startup_checks(
            args.seconds,
            args.net_if,
            args.policy_path,
            latent_variant=args.latent_variant,
            sensor_clock=args.sensor_clock,
            **model_options,
        )
    except Exception as exc:
        report = dict(
            passed=False,
            protocol=protocol,
            error=str(exc),
            mode="read-only" if args.read_only else "synthetic",
            publisher_created=False,
            motion_mode_released=False,
            robot_actions=False,
        )
    if args.read_only and report["passed"]:
        hardware = report.get("hardware") or {}
        clock_verified = (
            hardware.get("source_clock_verified") is True
            if args.sensor_clock == DDS_SOURCE_CLOCK
            else hardware.get("native_hz") in NATIVE_RATES_HZ
        )
        if (
            report.get("mode") != "read-only"
            or report.get("protocol") != protocol
            or report.get("net_if") != args.net_if
            or hardware.get("sensor_clock", "tick") != args.sensor_clock
            or not clock_verified
            or hardware.get("tick_unit_s") != 0.001
            or not hardware.get("continuous_samples")
        ):
            report.update(passed=False, error=f"{label} real readiness requires verified physical feedback metadata")
    if not report["passed"]:
        gate_path.unlink(missing_ok=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if args.read_only and report["passed"]:
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
