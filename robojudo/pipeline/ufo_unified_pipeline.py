"""Single 50 Hz UFO writer. Only the reference changes between walk and video."""

import logging

import numpy as np

from robojudo.controller.ufo_edit_input import EditInput
from robojudo.estimation.ahrs_sensor import EstimatorProcess
from robojudo.pipeline import pipeline_registry
from robojudo.pipeline.ufo_amo_pipeline import UfoAmoPipeline, VisualExpired
from robojudo.pipeline.ufo_c_full4_pipeline import UfoCFull4Pipeline
from robojudo.policy.ufo_heading_policy import heading
from robojudo.tasks.video_edit import VideoEditor

logger = logging.getLogger(__name__)


def _angle(x):
    return float(np.arctan2(np.sin(x), np.cos(x)))


def _quat(yaw):
    return np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])


@pipeline_registry.register
class UfoUnifiedPipeline(UfoCFull4Pipeline):
    ufo_only = True
    version_label = "UFO unified"

    def __init__(self, cfg, *, clock=None):
        self.inputs = None
        try:
            super().__init__(cfg, clock=clock)
            if not self._real_mode and self._sim_supported:
                self.env.weigh_support = True
                # A new thread would otherwise inherit the 50 Hz control core.
                if self._cpu_affinity and self._control_cpu is not None:
                    self.env.physics_affinity = self._cpu_affinity - {
                        self._control_cpu, self.policy.policy.actor_worker_cpu,
                    }
        except BaseException:
            if self.inputs is not None:
                self.inputs.close()
            raise

    def _create_estimator(self, cfg):
        self.position_source = "mt" if cfg.mt_release else "h" if cfg.h_release else None
        if not self.position_source:
            return super()._create_estimator(cfg)
        return EstimatorProcess(
            cfg.policy.model_dir, affinity=self._cpu_affinity, max_age_s=cfg.estimate_timeout_s,
            sensor_clock=getattr(cfg.env, "sensor_clock", "tick"), h_release=cfg.h_release,
            mt_release=cfg.mt_release,
            joint_names=list(cfg.policy.action_dof.joint_names),
        )

    def _prepare_unified(self, cfg):
        policy = self.policy.policy
        self.ufo_model = getattr(policy, "model_name", "stable")
        if self.ufo_model == "192m":
            self.policy_version = "192m-c14000"
            logger.warning("Experimental 192M + C14000. Previous motion tests recorded falls and extra flight.")
        self.editor = VideoEditor(policy.default_pos, policy.manifest["joint_names"],
                                  backward_path=cfg.backward_path,
                                  video_backward=policy.video_backward if self.ufo_model == "192m" else None)
        if self.ufo_model == "192m":
            # Validate actual B -> C -> Actor execution before ensure_debug_mode releases SDK control.
            try:
                obs = np.concatenate((np.zeros(465, np.float32), self.editor.encoder.idle))
                action = policy.get_action(obs)
                if action.shape != (29,) or not np.isfinite(action).all() or policy.correction_fallback_count:
                    raise ValueError("192m preflight failed")
            finally:
                policy.reset()
        logger.info("UFO model=%s, yaw step=%d, checkpoint=%s",
                    self.ufo_model, policy.selected_step, policy.policy_path)
        self.inputs = EditInput(source=cfg.control_input, mouse=cfg.mouse_hands,
                                real=self._real_mode, clock=self._clock, affinity=self._cpu_affinity)
        self._last_z = self._blend_z = None
        self._yaw = self._base_yaw = 0.
        self._visual_session = None
        self._bad_position = 0

    def prepare(self, **kwargs):
        if self.position_source == "mt":
            logger.warning("MT: Y confirms stationary startup. Keep still for 3 s.")
        logger.warning("UFO only. A pose, Y stationary calibration + walk, B video, Y/X walk, R2 stop")

    def _viewer_status(self):
        viewer = getattr(self.env, "viewer", None)
        if viewer is None:
            return
        hints = {"DISARMED": "A: prepare pose", "INITIALIZING": "Wait for pose",
                 "PREPARED": "Y: calibrate while still", "CALIBRATING": "Stand still",
                 "WALK": "UFO walk | B: video", "RESETTING_VISION": "UFO idle | Y/X: cancel",
                 "TRACKING": "UFO video + edits | Y/X: walk", "STOPPED": "Release, then A -> Y"}
        hint = "FAULT LOCKED: inspect logs" if self._fault_stop else hints[self.real_state]
        if self.position_source == "mt" and self.real_state in ("PREPARED", "CALIBRATING"):
            hint += " | MT: Y confirms 3 s of rest"
        viewer.control_status = (self.real_state, hint + " | Space/R2: stop")

    def _controls(self, ctrl):
        mode = {"WALK": "walk", "TRACKING": "video"}.get(self.real_state, "inactive")
        self._manual = self.inputs.poll(ctrl, mode=mode, remote=getattr(self.env, "_cycle_state", None))
        return self._manual.buttons, {}

    def _valid_source(self, source):
        if not UfoAmoPipeline._valid_source(self, source) or source.get("held"):
            return False
        if self._clock() - source["capture_time"] > self.cfg.visual_timeout_s:
            return False
        if source.get("unified_reference"):
            return True
        if self.position_source and not source.get("xy_valid", False):
            return False
        fields = ("session_id", "produced_time", "root_quaternion", "root_position",
                  "qpos", "state", "privileged_state", "z")
        return all(source.get(k) is not None for k in fields)

    def _switch(self, state, reason, source=None):
        """Crossfade latent and heading only. Actor history, AHRS and gains stay live."""
        self.editor.reset()
        self._bad_position = 0
        self._blend_start = self._clock()
        policy = self.policy.policy
        self._blend_z, self._blend_yaw = self._last_z, self._yaw - policy.fix_yaw
        policy.fix_yaw = 0.
        self._base_yaw = self._measured_yaw()
        self._visual_session = None if source is None else source["session_id"]
        if source is not None:
            self._video_heading = heading(source["root_quaternion"])
        self._neutral_since = None
        self._walking_unlocked = False
        self._source_play(state == "TRACKING")
        self._state(state, reason)

    def _measured_yaw(self):
        rotation = self._estimate["R"]
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def _arm(self, data, buttons, edge):
        if self.real_state == "STOPPED":
            if not any(buttons.values()):
                self._released_after_stop = True
            if self._fault_stop or not self._released_after_stop or not edge("A"):
                self._hold()
                return
        if edge("Y") and self.real_state == "PREPARED" and not buttons["X"]:
            self._epoch = self.estimator.calibrate()
            self._observing = True
            self._calibration_started = self._clock()
            self._state("CALIBRATING", "stationary calibration")
        elif self.real_state != "CALIBRATING" and edge("A") and not any(buttons[k] for k in ("Y", "B", "X")):
            self.policy.reset()
            self._begin("INITIALIZING", "A", data, self.cfg.init_seconds)
        if self.real_state == "DISARMED":
            if not self._real_mode and self.env.cfg_env.render:
                self.env.render_frame()
            return
        if self.real_state == "STOPPED":
            self._hold()
            return
        initializing = self.real_state == "INITIALIZING"
        self._send(self.profiles["UFO"].default_pos, "POSE", blend=initializing)
        if initializing and self._done():
            self._state("PREPARED", "pose complete; Y when stationary")
        elif self.real_state == "CALIBRATING":
            if edge("X") or self._clock() - self._calibration_started > self.cfg.calibration_timeout_s:
                self._observing = False
                self._state("PREPARED", "calibration cancelled or timed out; retry Y when still")
            elif self._estimate and self._estimate["epoch"] == self._epoch and self._estimate["ready"]:
                self._yaw, self._last_z = 0., None
                self.policy.policy.anchor(self._estimate, self._reference(0., None, None))
                self._switch("WALK", "calibration ready; center controls")
                self._sim_supported = False

    def _reference(self, yaw, z, source):
        # One continuous 50 Hz heading clock. Keep the optical timestamps for the
        # final freshness check; the optical sequence can restart independently.
        now = self._clock()
        return dict(unified_reference=True, valid=True, z=z, root_quaternion=_quat(yaw),
                    frame_id=self.timestep, sample_time=self.timestep * self.dt, session_id=self._epoch,
                    capture_time=now if source is None else source["capture_time"],
                    produced_time=now if source is None else source["produced_time"],
                    video_session=None if source is None else source["session_id"],
                    video_frame=None if source is None else source["frame_id"],
                    source_frame_id=None if source is None else source.get("source_frame_id"),
                    visual_reset_id=None if source is None else source.get("visual_reset_id"))

    def _route(self, source, edge):
        if edge("Y") or edge("X"):
            self._switch("WALK", "operator selected walk")
        elif edge("B"):
            controller = self._latent_ctrl()
            if controller.supports_visual_reset:
                self._visual_reset_request = controller.request_visual_reset()
                self._visual_reset_started = self._clock()
                self._switch("RESETTING_VISION", "B: waiting for fresh Teacher session")
                self.counts["visual_reset_requests"] += 1
                return
            if self._valid_source(source):
                self._switch("TRACKING", "fresh editable video", source)
            else:
                self.counts["B_rejected"] += 1
        if self.real_state == "RESETTING_VISION":
            elapsed = self._clock() - self._visual_reset_started
            if elapsed > self.cfg.visual_reset_timeout_s:
                self.counts["visual_reset_timeouts"] += 1
                self._switch("WALK", "visual reset timeout")
            elif (elapsed >= self.cfg.switch_seconds and source.get("visual_reset_ready")
                  and source.get("visual_reset_id") == self._visual_reset_request and self._valid_source(source)):
                self._switch("TRACKING", "fresh Teacher session", source)
        if self.real_state == "TRACKING":
            if not self._valid_source(source) or source["session_id"] != self._visual_session:
                self._switch("WALK", "stale/held video, invalid XY, loss or session change")
            elif self.position_source:
                self._bad_position = 0 if self._estimate.get("position_valid") else self._bad_position + 1
                if self._bad_position > 5 or self._estimate.get("position_fault"):
                    self._switch("WALK", f"{self.position_source.upper()} feedback unavailable")

    def _command(self, source):
        sample = self._manual
        yaw = self._measured_yaw()
        if self.real_state == "TRACKING":
            if sample.reset:
                self.editor.reset()
            if sample.trim:
                self.policy.policy.adjust_yaw_fix(np.deg2rad(5. * sample.trim))
            # MT's XY and heading share a world frame. Actor/C_full4 still use AHRS.
            position_yaw = self._estimate.get("position_yaw")
            z = self.editor.video(source, self._estimate["q"], sample.move, sample.hands,
                                  xy=self._estimate.get("position_xy") if self._estimate.get("position_valid") else None,
                                  yaw=yaw if position_yaw is None else position_yaw,
                                  feedback=bool(self.position_source))
            command = self._base_yaw + _angle(heading(source["root_quaternion"]) - self._video_heading)
        else:
            if not self._walking_unlocked:
                if sample.reset or np.any(sample.move) or sample.yaw_rate or self.real_state != "WALK":
                    self._neutral_since = None
                elif self._neutral_since is None:
                    self._neutral_since = self._clock()
                elif self._clock() - self._neutral_since >= self.cfg.neutral_seconds:
                    self._walking_unlocked = True
            move, turn = (sample.move, sample.yaw_rate) if self._walking_unlocked else ((0., 0.), 0.)
            z, offset = self.editor.walk(move, turn, yaw)
            command = self._base_yaw + offset
        alpha = self._smooth((self._clock() - self._blend_start) / self.cfg.switch_seconds)
        if self._blend_z is not None and alpha < 1:
            mixed = (1 - alpha) * self._blend_z + alpha * z
            norm = float(np.linalg.norm(mixed))
            if norm < 1e-5:
                raise ValueError("Degenerate UFO reference transition")
            z = (16. / norm * mixed).astype(np.float32)
            command = self._blend_yaw + alpha * _angle(command - self._blend_yaw)
        return z, command

    def _advance_with_visual_reset(self, data, ctrl, buttons, axes):
        def edge(key):
            return buttons[key] and not self._previous_buttons[key]

        if self.real_state not in ("WALK", "RESETTING_VISION", "TRACKING"):
            self._arm(data, buttons, edge)
            return
        source = ctrl["LatentCtrl"]
        self._route(source, edge)
        tracking = self.real_state == "TRACKING"
        z, yaw = self._command(source)
        ref = self._reference(yaw, z, source if tracking else None)
        request = {**ctrl, "LatentCtrl": ref}
        target = self._ufo_target(data, request)
        try:
            self._send(target, "UFO", request)
        except VisualExpired:
            if not tracking:
                raise
            self._switch("WALK", "visual expired before send")
            self._hold()
            return
        self._last_z, self._yaw = z, yaw
        self.counts["video_frames" if tracking else "walk_frames"] += 1
        row = self.video_metrics[-1]
        row.update(ufo_model=self.ufo_model, z_source="video" if tracking else "walk", edit=self.editor.metrics(),
                   input_reason=self._manual.reason, h_valid=self._estimate.get("h_valid"),
                   video_session=source.get("session_id") if tracking else None,
                   video_frame=source.get("frame_id") if tracking else None)
        row["position_source"] = self.position_source or "none"
        if self.position_source:
            for field in ("valid", "status", "lost", "xy", "vxy", "yaw"):
                key = "position_" + field
                value = self._estimate.get(key)
                row[key] = value.tolist() if isinstance(value, np.ndarray) else value
        if not tracking:
            for key in ("capture_to_pd_s", "produce_to_pd_s", "capture_to_send_s", "produce_to_send_s"):
                row[key] = None
        if not self._real_mode:
            row["base_height_m"] = float(self.env.data.qpos[2])
            row["base_tilt_rad"] = float(np.arccos(np.clip(self.env.data.xmat[1, 8], -1., 1.)))

    def metrics(self):
        result = super().metrics()
        model = self.policy.policy.manifest
        result.update(ufo_model=self.ufo_model, actor_sha256=model["actor_sha256"],
                      backward_sha256=model["backward_sha256"], position_source=self.position_source or "none",
                      calibration_samples=600 if self.position_source == "mt" else 200)
        return result

    def safe_stop(self):
        try:
            super().safe_stop()
        finally:
            if self.inputs is not None:
                self.inputs.close()
                self.inputs = None
