"""V7 artifacts/concurrent budget check and strictly subscriber-only G1 preflight."""

import argparse
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from robojudo.config.config_manager import ConfigManager
from robojudo.policy.ufo_v7_policy import UfoV7Policy
from robojudo.video.model_assets import ROOT, load_root_head
from robojudo.video.v7_estimator import DeviceTickClock, EstimatorProcess, SensorSample, pin_cpu


def run_checks(seconds=10.0, net_if=None, domain=0):
    """No command publisher, environment, controller or motion-mode client here."""
    torch.set_num_threads(1)
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    control_cpu = pin_cpu("control")
    cfg = ConfigManager("g1_ufo_video_camera_v7").get_cfg()
    policy = UfoV7Policy(cfg.policy)
    load_root_head("cpu")
    obs = np.zeros(481, np.float32)
    for _ in range(20):
        policy.get_action(obs)
    estimator = EstimatorProcess(cfg.policy.model_dir, affinity=affinity)
    reader = None
    stop = threading.Event()
    thread = None
    errors, samples = [], []
    clock = DeviceTickClock()
    actor_s, ages = [], []
    started = time.monotonic()

    def receive(snapshot):
        try:
            timestamp = clock.convert(snapshot.tick)
            samples.append((timestamp, snapshot.received_at, float(np.linalg.norm(snapshot.accelerometer))))
            estimator.submit(
                SensorSample(
                    timestamp, snapshot.received_at, snapshot.q, snapshot.dq, snapshot.gyroscope, snapshot.accelerometer
                )
            )
        except Exception as exc:
            errors.append(str(exc))
            raise

    def synthetic():
        next_at = time.monotonic()
        i = 0
        while not stop.is_set():
            now = time.monotonic()
            if now < next_at:
                stop.wait(next_at - now)
                continue
            try:
                estimator.submit(
                    SensorSample(
                        i * 0.005,
                        now,
                        np.asarray(policy.default_pos),
                        np.zeros(29),
                        np.zeros(3),
                        np.array([0.0, 0.0, 9.81]),
                    )
                )
            except Exception as exc:
                errors.append(str(exc))
                return
            i += 1
            next_at += 0.005

    try:
        if net_if is not None:
            from check_ufo_m0_real import check_host

            from robojudo.environment.utils.g1_dds import G1StateReader

            check_host(net_if, "unitree_sdk2py")
            reader = G1StateReader(net_if, domain_id=domain, preserve_sensors=True)
            with reader._condition:
                reader.sensor_callback = receive
            reader.wait(5.0)
        else:
            thread = threading.Thread(target=synthetic, daemon=True)
            thread.start()
        estimator.calibrate()
        next_at = time.monotonic()
        until = next_at + seconds
        while time.monotonic() < until:
            if reader is not None:
                reader.latest()
                if reader.sensor_stream_fault:
                    raise RuntimeError(reader.sensor_stream_fault)
            if errors:
                raise RuntimeError(errors[0])
            tick = time.monotonic()
            snapshot = estimator.latest(require_fresh=False)
            if snapshot is not None:
                policy.update_sensor(snapshot)
                # Include live observation packing and Actor, not just a timer around Torch.
                source = dict(
                    session_id=1,
                    frame_id=0,
                    sample_time=0.0,
                    z=policy.z,
                    root_position=np.zeros(3),
                    root_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
                )
                if policy.alignment is None:
                    policy.anchor(snapshot, source)
                obs, _ = policy.get_observation(None, {"LatentCtrl": source})
                policy.get_action(obs)  # Compute only; no unpublished target is committed to action history.
                ages.append(time.monotonic() - snapshot["received_at"])
                actor_s.append(time.monotonic() - tick)
            next_at += 0.02
            time.sleep(max(0.0, next_at - time.monotonic()))
        latest = estimator.latest(require_fresh=True)
        if latest is None or len(actor_s) < seconds * 40:
            raise RuntimeError("Insufficient concurrent control/estimator samples")
        timing = dict(
            estimator_compute_p99_s=latest["compute_p99_s"],
            estimator_compute_max_s=latest["compute_max_s"],
            estimator_overruns=latest["overruns"],
            estimator_samples=latest["samples"],
            control_compute_p99_s=float(np.percentile(actor_s, 99)),
            control_compute_max_s=max(actor_s),
            estimate_age_max_s=max(ages),
            control_cycles=len(actor_s),
            measured_seconds=time.monotonic() - started,
        )
        hardware = None
        if net_if is not None:
            raw = np.array(samples)
            if len(raw) < seconds * 180:
                raise RuntimeError("Insufficient raw feedback samples")
            dt = np.diff(raw[:, 0])
            host_span = raw[-1, 1] - raw[0, 1]
            ratio = (raw[-1, 0] - raw[0, 0]) / host_span
            period = float(np.median(dt))
            if min(abs(period - 0.002), abs(period - 0.005)) > 1e-5 or not 0.98 <= ratio <= 1.02:
                raise RuntimeError(f"Unverified device clock/rate: period={period}, device/host={ratio}")
            if not 8.81 < float(np.median(raw[:, 2])) < 10.81:
                raise RuntimeError("Stationary raw IMU specific-force magnitude must be near 9.81m/s²")
            hardware = dict(
                native_hz=1 / period,
                tick_unit_s=0.001,
                device_host_ratio=ratio,
                raw_samples=len(raw),
                imu_force_median_m_s2=float(np.median(raw[:, 2])),
                reader=reader.metrics(),
            )
        passed = bool(
            timing["estimator_compute_p99_s"] < 0.005
            and timing["control_compute_p99_s"] < 0.02
            and timing["estimate_age_max_s"] <= 0.02
            and not errors
        )
        return dict(
            passed=passed,
            checked_at=time.time(),
            net_if=net_if,
            control_cpu=control_cpu,
            actor_sha256=policy.manifest["actor_sha256"],
            contact_sha256=policy.manifest["contact_sha256"],
            timing=timing,
            hardware=hardware,
            publisher_created=False,
            motion_mode_released=False,
            robot_actions=False,
            mode="read-only" if net_if is not None else "synthetic",
        )
    finally:
        stop.set()
        if reader is not None:
            with reader._condition:
                reader.sensor_callback = None
            reader.close()
        if thread is not None:
            thread.join(timeout=1)
        estimator.close()
        if affinity is not None:
            os.sched_setaffinity(0, affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net-if")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--output", default=str(ROOT / ".local/ufo_v7/synthetic_preflight.json"))
    args = parser.parse_args()
    if args.seconds < 5 or args.read_only != bool(args.net_if):
        parser.error("Use >=5 seconds; real checks require both --read-only and --net-if")
    gate = ROOT / ".local/ufo_v7/real_readiness.json"
    if args.read_only:
        gate.unlink(missing_ok=True)  # A failed new preflight invalidates a previous pass.
    try:
        report = run_checks(args.seconds, args.net_if)
    except Exception as exc:
        report = dict(
            passed=False,
            error=str(exc),
            mode="read-only" if args.read_only else "synthetic",
            publisher_created=False,
            motion_mode_released=False,
            robot_actions=False,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if args.read_only and report["passed"]:
        gate.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
