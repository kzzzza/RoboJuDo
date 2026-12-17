"""AMO -> static IMU calibration -> heading-conditioned control, one guarded writer."""

import gc
import torch
import logging
import os
import time

import numpy as np

from robojudo.video import ufo_trace as trace
from robojudo.video.latent_packet import reference_time

from robojudo.pipeline.ufo_yaw_trim import ManualYawTrimInput
from robojudo.pipeline.ufo_amo_pipeline import AXES, UfoAmoPipeline
from robojudo.config.g1.env.g1_env_cfg import G1_29DoF
from robojudo.estimation.sensor_stream import DeviceTickClock, SensorSample
from robojudo.video.cpu_affinity import pin_cpu
from robojudo.video.cpu_affinity import actor_worker_cpu
from robojudo.estimation.ahrs_sensor import EstimatorProcess

logger = logging.getLogger(__name__)


class UfoHeadingPipeline(UfoAmoPipeline):
    version_label = "Heading"
    policy_version = "heading"

    def __init__(self, cfg, *, clock=None):
        self._calibration_visual_session = None
        self._yaw_trim_input = ManualYawTrimInput()
        self._yaw_trim_steps = 0
        if cfg.policy.actor_worker_cpu is None:
            cfg.policy.actor_worker_cpu = actor_worker_cpu(
                os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
            )
        self._initialize_runtime(cfg, clock=clock)


    def _create_estimator(self, cfg):
        return EstimatorProcess(
            cfg.policy.model_dir, affinity=self._cpu_affinity, max_age_s=cfg.estimate_timeout_s,
            sensor_clock=getattr(cfg.env, "sensor_clock", "tick"),
        )

    def prepare(self, **kwargs):
        logger.info("Manual yaw trim in TRACKING: [ / ] = -/+5 deg; real RightX left/right = -/+5 deg, recenter to repeat")
        logger.warning("%s disarmed: A=3s pose, Y=AMO, B=1s stationary AHRS calibration then tracking, R2=stop", self.version_label)

    def _controls(self, ctrl):
        buttons, axes = super()._controls(ctrl)
        self._yaw_trim_steps = self._yaw_trim_input.poll(
            ctrl,
            active=self.real_state == "TRACKING" and not self._fault_stop
            and not any(buttons[key] for key in ("R2", "Y", "X")),
            remote=self._real_mode or "UnitreeCtrl" in ctrl,
        )
        return buttons, axes

    def _viewer_status(self):
        super()._viewer_status()
        viewer = getattr(self.env, "viewer", None)
        if viewer is not None:
            state, hint = viewer.control_status
            fix_deg = np.rad2deg(self.policy.policy.fix_yaw)
            viewer.control_status = (state, f"{hint} | fix_yaw={fix_deg:+.0f} deg; [ / ]: -/+5 deg in TRACKING")

    def _valid_source(self, source):
        if not UfoAmoPipeline._valid_source(self, source):
            return False
        if self._clock() - reference_time(source) > self.cfg.visual_timeout_s or source.get("root_quaternion") is None:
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
        if self._yaw_trim_steps:
            policy = self.policy.policy
            policy.adjust_yaw_fix(self._yaw_trim_steps * ManualYawTrimInput.STEP_RAD)
            self.events.append(dict(at=self._clock(), step=self.timestep,
                                    previous=self.real_state, state=self.real_state,
                                    reason="manual yaw compensation", event="manual_yaw_fix",
                                    steps=self._yaw_trim_steps, fix_yaw_rad=policy.fix_yaw))
            logger.info("%s manual fix_yaw=%+.1f deg (error=command-estimated-fix)",
                        self.version_label, np.rad2deg(policy.fix_yaw))
            self._yaw_trim_steps = 0
            self._viewer_status()
        self._advance_calibrated(data, ctrl, buttons, axes)

    def _send(self, target, mode, ctrl=None, blend=False):
        self._send_estimated(target, mode, ctrl, blend)

    def metrics(self):
        result = self._estimator_metrics()
        policy = self.policy.policy
        result.update(
            policy_version=self.policy_version,
            policy_path=str(policy.policy_path),
            policy_sha256=policy.policy_sha256,
            selected_step=policy.selected_step,
            **policy.yaw_metrics(),
            calibration_samples=200,
            actor_threads=policy.actor_threads,
            actor_worker_cpu=policy.actor_worker_cpu,
        )
        return result


    def _initialize_runtime(self, cfg, *, clock=None):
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
        if trace.enabled and not dry_run:
            began = time.monotonic()
        buttons = self._previous_buttons.copy()
        self._feedback_valid_cycle = False
        try:
            if not self._real_mode:
                self.env.support_pose = self._sim_anchor.copy() if self._sim_supported else None
            self.env.update()
            data = self.env.get_data()
            self._check_feedback(data)
            if trace.enabled and not dry_run:
                snapshot = getattr(self.env, "_cycle_state", None) if self._real_mode else None
                trace.mark("feedback", step=self.timestep, q=np.asarray(data.dof_pos).copy(),
                           received_at=getattr(snapshot, "received_at", None),
                           tick=getattr(snapshot, "tick", None))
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
            self._advance_with_visual_reset(data, ctrl, buttons, axes)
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
                if trace.enabled:
                    trace.mark("cycle", start=began, step=self.timestep - 1, state=self.real_state)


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
