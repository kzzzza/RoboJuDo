"""AMO -> static IMU calibration -> M0 + heading residual, one guarded writer."""

import gc
import torch
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from robojudo.environment.utils.g1_dds import DDS_SOURCE_CLOCK
from robojudo.pipeline import pipeline_registry
from robojudo.pipeline.ufo_amo_pipeline import AXES, UfoAmoPipeline
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.estimation.sensor_stream import DeviceTickClock, SensorSample
from robojudo.video.cpu_affinity import pin_cpu
from robojudo.video.v8_assets import actor_worker_cpu, policy_identity
from robojudo.estimation.v8_sensor import EstimatorProcess

logger = logging.getLogger(__name__)


def check_real_gate(cfg, *, identity_fn=None, protocol="ufo_v8_heading_v1"):
    try:
        gate = json.loads(Path(cfg.real_readiness_file).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Heading policy needs its successful read-only preflight before real startup") from exc
    identity = (identity_fn or policy_identity)(cfg.policy.model_dir, cfg.policy.policy_path)
    if (
        not gate.get("passed")
        or gate.get("mode") != "read-only"
        or not gate.get("hardware")
        or gate.get("protocol") != protocol
        or gate.get("net_if") != cfg.env.unitree.net_if
        or gate.get("policy_identity") != identity
        or not 0 <= time.time() - gate.get("checked_at", 0) <= 3600
    ):
        raise ValueError("Heading policy read-only readiness gate is stale or does not match the selected policy/interface")
    hardware = gate["hardware"]
    sensor_clock = hardware.get("sensor_clock", "tick")
    if sensor_clock not in ("tick", DDS_SOURCE_CLOCK) or (
        sensor_clock == DDS_SOURCE_CLOCK
        and (hardware.get("source_clock_verified") is not True or hardware.get("continuous_samples") is not True)
    ):
        raise ValueError("Heading policy readiness gate lacks a verified sensor clock")
    return sensor_clock


@pipeline_registry.register
class UfoV8Pipeline(UfoAmoPipeline):
    version_label = "V8"
    policy_version = "v8"

    def __init__(self, cfg, *, clock=None):
        self._calibration_visual_session = None
        if cfg.policy.actor_worker_cpu is None:
            cfg.policy.actor_worker_cpu = actor_worker_cpu(
                os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
            )
        self._initialize_runtime(cfg, clock=clock)

    def _check_real_gate(self, cfg):
        sensor_clock = check_real_gate(cfg)
        if sensor_clock is not None:
            cfg.env.sensor_clock = sensor_clock

    def _create_estimator(self, cfg):
        return EstimatorProcess(
            cfg.policy.model_dir, affinity=self._cpu_affinity, max_age_s=cfg.estimate_timeout_s,
            sensor_clock=getattr(cfg.env, "sensor_clock", "tick"),
        )

    def prepare(self, **kwargs):
        logger.warning("%s disarmed: A=3s pose, Y=AMO, B=1s stationary AHRS calibration then tracking, R2=stop", self.version_label)

    def _valid_source(self, source):
        if not UfoAmoPipeline._valid_source(self, source):
            return False
        if self._clock() - source["capture_time"] > self.cfg.visual_timeout_s or source.get("root_quaternion") is None:
            return False
        if (
            self.real_state in ("SETTLING", "CALIBRATING")
            and source.get("session_id") != self._calibration_visual_session
        ):
            return False
        alignment = self.policy.policy.alignment
        return not (
            self.real_state in ("TO_UFO", "TRACKING")
            and (alignment is None or source.get("session_id") != alignment.session)
        )

    def _advance(self, data, ctrl, buttons, axes):
        def edge(key):
            return buttons[key] and not self._previous_buttons[key]

        if self.real_state == "AMO" and edge("B") and not (edge("Y") or edge("X")):
            if self._valid_source(ctrl["LatentCtrl"]):
                self._calibration_visual_session = ctrl["LatentCtrl"].get("session_id")
        self._advance_calibrated(data, ctrl, buttons, axes)

    def _send(self, target, mode, ctrl=None, blend=False):
        self._send_estimated(target, mode, ctrl, blend)
        if mode == "UFO":
            policy = self.policy.policy
            self.video_metrics[-1].update(
                command_yaw_rad=policy.command_yaw,
                estimated_yaw_rad=policy.estimated_yaw,
                yaw_error_rad=float(
                    np.arctan2(
                        np.sin(policy.command_yaw - policy.estimated_yaw),
                        np.cos(policy.command_yaw - policy.estimated_yaw),
                    )
                ),
                residual_max=float(np.max(np.abs(policy.last_residual))),
                policy_sha256=policy.policy_sha256,
            )

    def metrics(self):
        result = self._estimator_metrics()
        policy = self.policy.policy
        result.update(
            policy_version=self.policy_version,
            policy_path=str(policy.policy_path),
            policy_sha256=policy.policy_sha256,
            selected_step=policy.selected_step,
            command_yaw_rad=policy.command_yaw,
            estimated_yaw_rad=policy.estimated_yaw,
            calibration_samples=200,
            actor_threads=policy.actor_threads,
            actor_worker_cpu=policy.actor_worker_cpu,
        )
        return result


    def _initialize_runtime(self, cfg, *, clock=None):
        if not cfg.env.is_sim:
            self._check_real_gate(cfg)  # BEFORE any motion-mode release or publisher creation
        self._cpu_affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        self._control_cpu = pin_cpu("control")
        self._gc_enabled = gc.isenabled()
        gc.disable()
        torch.set_num_threads(1)
        self._observing = False
        self._epoch = 0
        self._estimate = None
        self._estimator_closed = False
        self._tick_clock = DeviceTickClock()
        self._sensor_error = None
        self._sim_sensor_time = None
        self._estimate_age_max_s = 0.0
        self._send_estimate_age_max_s = 0.0
        try:
            # Load/warm the independent estimator before the parent's SDK mode
            # release. Startup never uses an unprepared model on the robot.
            self.estimator = self._create_estimator(cfg)
            super().__init__(cfg, clock=clock)
            if not self._real_mode:
                self._sim_stand_anchor = self._sim_anchor.copy()
            self._sensor_indices = np.array(
                [self.env.joint_names.index(n) for n in self.policy.manifest["joint_names"]]
            )
            self._motor_indices = np.array(
                [G1_29DoF().joint_names.index(n) for n in self.policy.manifest["joint_names"]]
            )
            if self._real_mode:
                with self.env._reader._condition:
                    self.env._reader.sensor_callback = self._real_sensor
            else:
                self.env.sensor_callback = self._sim_sensor
        except BaseException:
            if hasattr(self, "estimator"):
                self.estimator.close()
            if self._cpu_affinity is not None:
                os.sched_setaffinity(0, self._cpu_affinity)
            if self._gc_enabled:
                gc.enable()
            raise



    def _real_sensor(self, snapshot):
        if self._sensor_error is not None:
            return
        try:
            self.estimator.submit(
                SensorSample(
                    snapshot.sensor_time if snapshot.sensor_time is not None else self._tick_clock.convert(snapshot.tick),
                    snapshot.received_at,
                    snapshot.q[self._motor_indices],
                    snapshot.dq[self._motor_indices],
                    snapshot.gyroscope,
                    snapshot.accelerometer,
                )
            )
        except Exception as exc:
            # Estimation failure latches control, while still allowing a fresh
            # measured-position hold through the healthy telemetry reader.
            self._sensor_error = str(exc)



    def _sim_sensor(self, data):
        if self._sensor_error is not None:
            return
        if self._sim_sensor_time is not None and float(data.time) - self._sim_sensor_time < 0.005 - 1e-8:
            return
        self._sim_sensor_time = float(data.time)
        try:
            self.estimator.submit(
                SensorSample(
                    float(data.time),
                    time.monotonic(),
                    data.qpos[-29:][self._sensor_indices].copy(),
                    data.qvel[-29:][self._sensor_indices].copy(),
                    data.sensor("imu_ang_vel").data.copy(),
                    data.sensor("imu_lin_acc").data.copy(),
                )
            )
        except Exception as exc:
            self._sensor_error = str(exc)



    def _begin_amo(self, reason, data):
        self._observing = False
        self.policy.policy.alignment = None
        super()._begin_amo(reason, data)



    def _stop(self, reason, fault):
        self._observing = False
        self.policy.policy.alignment = None
        super()._stop(reason, fault)
        if not self._real_mode and not fault and getattr(self.cfg, "sim_initial_support", False):
            # The explicit suspension fixture represents an operator hoisting
            # the stopped simulator back upright before A. No real behavior changes.
            self._sim_anchor = self._sim_stand_anchor.copy()



    def _send_estimated(self, target, mode, ctrl=None, blend=False):
        if mode == "UFO" and (
            self._estimate is None or not self._estimate["ready"] or self._estimate["epoch"] != self._epoch
        ):
            raise ValueError(f"Uncalibrated {self.version_label} estimate")
        if mode == "UFO":
            self.estimator.latest(require_fresh=True)
            estimate_age = time.monotonic() - self._estimate["received_at"]
            if not 0 <= estimate_age <= self.cfg.estimate_timeout_s:
                raise ValueError(
                    f"Estimate used by Actor expired before command send "
                    f"(age={estimate_age:.6f}s, limit={self.cfg.estimate_timeout_s:g}s)"
                )
        super()._send(target, mode, ctrl, blend)
        self.policy.policy.record_applied(self._last_q[self._sensor_indices])
        if mode == "UFO":
            now = time.monotonic()
            self._send_estimate_age_max_s = max(self._send_estimate_age_max_s, now - self._estimate["received_at"])
            self.video_metrics[-1].update(
                command_sent_at=now,
                capture_to_send_s=now - ctrl["LatentCtrl"]["capture_time"],
                produce_to_send_s=now - ctrl["LatentCtrl"]["produced_time"],
                estimate_age_at_send_s=now - self._estimate["received_at"],
                estimate_epoch=self._estimate["epoch"],
                estimate_timestamp=self._estimate["timestamp"],
                estimator_compute_s=self._estimate.get("compute_s"),
            )



    def _hold(self):
        super()._hold()
        if self._has_actuated:
            self.policy.policy.record_applied(self._last_q[self._sensor_indices])



    def _advance_calibrated(self, data, ctrl, buttons, axes):
        def edge(key):
            return buttons[key] and not self._previous_buttons[key]

        zero = dict.fromkeys(AXES, 0.0)
        source = ctrl["LatentCtrl"]
        # Handle the two additional startup phases without the old SETTLING auto-handoff.
        if self.real_state == "AMO" and edge("B") and not (edge("Y") or edge("X")):
            if self._valid_source(source):
                self._settle_axes = self._last_axes.copy()
                self._begin("SETTLING", "B: stop walking before calibration", data, self.cfg.settle_seconds)
            else:
                self.counts["B_rejected"] += 1
                logger.warning(
                    "%s B rejected: fresh z/root packet required (valid=%s, age=%s, root=%s)",
                    self.version_label,
                    source.get("valid"),
                    source.get("age"),
                    source.get("root_quaternion") is not None,
                )
        if self.real_state in ("SETTLING", "CALIBRATING"):
            if edge("Y") or edge("X") or not self._valid_source(source):
                self._begin_amo("calibration interrupted / visual invalid", data)
                self._send(self._amo_target(data, zero), "AMO", blend=True)
                return
            if self.real_state == "SETTLING":
                alpha = self._smooth((self._clock() - self._transition["start"]) / self.cfg.settle_seconds)
                self._send(self._amo_target(data, {k: v * (1 - alpha) for k, v in self._settle_axes.items()}), "AMO")
                if self._done():
                    self._epoch = self.estimator.calibrate()
                    self._observing = True
                    self._calibration_started = self._clock()
                    self._state("CALIBRATING", f"stationary calibration epoch {self._epoch}")
            else:
                self._send(self._amo_target(data, zero), "AMO")
                if self._clock() - self._calibration_started > self.cfg.calibration_timeout_s:
                    self.counts["calibration_timeouts"] += 1
                    fields = ("count", "gyro_norm", "dq_max", "force_norm", "upright")
                    diagnostic = {k: self._estimate.get(k) for k in fields} if self._estimate is not None else None
                    self._begin_amo(f"stationary calibration timeout; press B to retry; sensors={diagnostic}", data)
                elif self._estimate is not None and self._estimate["epoch"] == self._epoch and self._estimate["ready"]:
                    if time.monotonic() - self._estimate["received_at"] > self.cfg.estimate_timeout_s:
                        raise ValueError("Calibration estimate expired during AMO inference")
                    if self._valid_source(source):
                        self.policy.policy.anchor(self._estimate, source)
                        self._source_play(True)
                        self._begin(
                            "TO_UFO", "calibration ready; live reference anchored", data, self.cfg.switch_seconds
                        )
                    else:
                        self._begin_amo("visual expired before calibration handoff", data)
            return
        super()._advance(data, ctrl, buttons, axes)



    def step(self, dry_run=False):
        buttons = self._previous_buttons.copy()
        self._feedback_valid_cycle = False
        try:
            if not self._real_mode:
                self.env.support_pose = self._sim_anchor.copy() if self._sim_supported else None
            self.env.update()
            data = self.env.get_data()
            self._check_feedback(data)
            ctrl = self.ctrl_manager.get_ctrl_data(data)
            buttons, axes = self._controls(ctrl)
            if dry_run:
                return
            if buttons["R2"]:
                self._stop("R2", False)
                self._hold()
                return
            if self._fault_stop:
                # Locked faults never run models or log the same traceback every
                # cycle. Fresh feedback can still drive the explicit hold writer.
                self._hold()
                return
            if self._sensor_error is not None:
                raise ValueError(self._sensor_error)
            if self._real_mode and getattr(self.env._reader, "sensor_stream_fault", None):
                raise ValueError(self.env._reader.sensor_stream_fault)
            self._estimate = self.estimator.latest(require_fresh=self._observing)
            if self._estimate is not None:
                age_s = self._estimate["age_s"]
                self._estimate_age_max_s = max(self._estimate_age_max_s, age_s)
                if not 0 <= age_s <= self.cfg.estimate_timeout_s:
                    raise ValueError(f"Estimator data exceeded {1000 * self.cfg.estimate_timeout_s:g}ms age limit")
                self.policy.policy.update_sensor(self._estimate)
            if self.cfg.do_safety_check and not self._attitude_is_valid():
                raise ValueError("Invalid or fallen base attitude")
            self._advance(data, ctrl, buttons, axes)
        except Exception as exc:
            logger.exception("%s control fault", self.version_label)
            self._stop(str(exc), True)
            if self._feedback_valid_cycle:
                self._hold()
            else:
                raise
        finally:
            self._previous_buttons = buttons
            if not dry_run:
                self.timestep += 1
                self.counts["cycles"] += 1
                self.ctrl_manager.post_step_callback({"COMMANDS": []})



    def safe_stop(self):
        try:
            super().safe_stop()
        finally:
            if not self._estimator_closed:
                if self._real_mode:
                    with self.env._reader._condition:
                        self.env._reader.sensor_callback = None
                else:
                    self.env.sensor_callback = None
                self.estimator.close()
                self._estimator_closed = True
                if self._cpu_affinity is not None:
                    os.sched_setaffinity(0, self._cpu_affinity)
                if self._gc_enabled:
                    gc.enable()



    def _estimator_metrics(self):
        result = super().metrics()
        if not self._real_mode and hasattr(self.env, "timing_metrics"):
            result["simulation"] = self.env.timing_metrics()
        result["estimator"] = (
            None
            if self._estimate is None
            else {k: v for k, v in self._estimate.items() if not isinstance(v, np.ndarray)}
        )
        result["calibration_epoch"] = self._epoch
        result["control_cpu"] = self._control_cpu
        result["estimate_timeout_s"] = self.cfg.estimate_timeout_s
        result["estimate_age_max_s"] = self._estimate_age_max_s
        result["estimate_age_at_send_max_s"] = self._send_estimate_age_max_s
        result["estimator_p99_scope"] = "last 4096 estimates; counts and maxima cover the full run"
        return result
