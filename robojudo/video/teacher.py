"""Causal TCAM -> latest Decoder pose -> held motion history -> UFO B.

Inspired by robojudo_ly's run_rgb2sm_vision.py: past-only context, newest frame,
first-frame padding and hold across skipped samples. Its actor consumes u;
UFO instead needs B's 256-D z and the same-frame pelvis root reference.
"""

from collections import deque
import logging
import time

import numpy as np

from .teacher_velocity import endpoint_observations, velocity_options
from .vision_worker import Sample, VisionWorker
from .vision_fast import FastVisionWorker


class TeacherDecoderB:
    WINDOW = 50

    def __init__(self, bundle, device, *, teacher_joint=False, teacher_angular=False,
                 teacher_valid_dt=False, xy_config=None):
        import torch
        from .root_xy import configured
        self.root_xy = configured(xy_config)
        self.velocity = velocity_options(joint=teacher_joint, angular=teacher_angular,
                                         valid_dt=teacher_valid_dt)
        bundle.verify()
        self.bundle, self.device = bundle, device
        from lib.model.g1_head import build_g1_regressor
        from lib.util.ufo_bfm import BackwardEncoder, source_adapter
        from lib.util.robot_rotation import rot6d_to_quat_wxyz

        # The delivery file includes contact weights, but only instantiate/load
        # its original G1 decoder. No contact model or IK is imported or called.
        payload = torch.load(bundle.ROOT / "models/g1_decoder_contact.pt", map_location="cpu", weights_only=True)
        self.decoder = build_g1_regressor(input_dim=1024, g1_dof=29,
                                         cfg=bundle.load_info()["frontend_constructor"]["g1_head_config"])
        self.decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
        self.decoder.to(device).eval()
        self.adapter = source_adapter()
        self.backward = BackwardEncoder()
        self.to_quaternion = rot6d_to_quat_wxyz
        self.timings = deque(maxlen=4096)
        self.reset()
        logging.getLogger(__name__).info("Teacher realtime: Decoder -> raw state -> B; contact/IK disabled")

    def reset(self):
        if getattr(self, "root_xy", None) is not None:
            self.root_xy.reset()
        self.motion_history = deque(maxlen=self.WINDOW)
        self.pose_age = deque(maxlen=self.WINDOW)
        self.capture_history = deque(maxlen=self.WINDOW)
        self.last_index = None
        self.last_state = None

    def compute(self, u, sample_time, *, captured_at=None, box=None, image_size=None, visual=None):
        import torch

        u = torch.as_tensor(u, device=self.device, dtype=torch.float32)
        if u.shape != (1024,) or not torch.isfinite(u).all():
            raise ValueError("Teacher requires one finite TCAM feature [1024]")
        if not np.isfinite(sample_time) or abs(sample_time * 30 - round(sample_time * 30)) > 1e-5:
            raise ValueError("Teacher requires a 30 Hz sample timestamp")
        index = round(sample_time * 30)
        token_xy = getattr(getattr(self, "root_xy", None), "uses_visual", False)
        if token_xy:
            xy_stamp = sample_time if captured_at is None else float(captured_at)
            if (not np.isfinite(xy_stamp) or
                    (self.root_xy.stamp is not None and xy_stamp <= self.root_xy.stamp)):
                raise ValueError("non-increasing XY capture time")
            if visual is not None and tuple(visual.shape) != (1024,):
                raise ValueError("expected one HMR2 image token")
        if self.velocity.get("valid_dt"):
            stamp = sample_time if captured_at is None else float(captured_at)
            if (not np.isfinite(stamp) or
                    (self.capture_history and stamp <= self.capture_history[-1])):
                raise ValueError("Teacher capture clock repeated/backwards; reset the stream")
        if self.last_index is not None and not 0 < index - self.last_index <= self.WINDOW:
            raise ValueError("Teacher sample timestamp repeated/backwards or gap requires reset")
        began = time.monotonic()
        with torch.inference_mode():
            motion = self.decoder(u[None])[0]
            quat = self.to_quaternion(motion[None, 3:9])[0].float().cpu().numpy()
            motion = motion.float().cpu().numpy()
        if (motion.shape != (38,) or not np.isfinite(motion).all() or not np.isfinite(quat).all()
                or not np.isclose(np.linalg.norm(quat), 1, atol=1e-3)):
            raise ValueError("Invalid teacher raw pose")
        decoded = time.monotonic()
        if (getattr(self, "root_xy", None) is not None
                and not np.array_equal(image_size, self.root_xy.size)):
            raise ValueError("image size differs from XY calibration")
        pose = (motion[:3].copy(), quat.copy(), motion[9:].copy())
        # B requires temporal velocities. Keep past emitted raw poses immutable;
        # do not re-decode/revise the previous 49 poses with today's TCAM window.
        if self.last_index is None:
            self.motion_history.extend([pose] * self.WINDOW)
        else:
            self.motion_history.extend([self.motion_history[-1]] * (index - self.last_index - 1))
            self.motion_history.append(pose)
        if self.velocity.get("valid_dt"):
            if self.last_index is None:
                # -1 marks initial padding. Positive ages mark actual holds.
                self.pose_age.extend([-1] * (self.WINDOW - 1))
                self.capture_history.extend(stamp + np.arange(1 - self.WINDOW, 0) / 30)
            else:
                self.pose_age.extend(range(1, index - self.last_index))
                self.capture_history.extend([self.capture_history[-1]] * (index - self.last_index - 1))
            self.pose_age.append(0)
            self.capture_history.append(stamp)
        self.last_index = index
        position, quaternion, dof = (np.stack(items) for items in zip(*self.motion_history))
        raw = dict(fps=np.array([30], np.int64), root_trans=position, root_rot_quat=quaternion, dof=dof)
        times = np.arange(index - self.WINDOW + 1, index + 1, dtype=np.float64) / 30
        # Preserve the existing B state/FK/joint mapping and velocity convention.
        # There is no contact inference, pose filter, IK or ground correction.
        if self.velocity:
            obs, privileged = endpoint_observations(
                self.adapter, raw, times, **self.velocity,
                valid=np.asarray(self.pose_age) == 0, observed=self.capture_history,
                prefix_age=max(0, self.pose_age[0]) if self.pose_age else 0)
        else:
            obs, privileged = self.adapter.observations(raw, times)
        z = self.backward.encode(obs[-1:], privileged[-1:])[0].copy()
        if z.shape != (256,) or not np.isfinite(z).all() or not np.isclose(np.linalg.norm(z), 16, atol=1e-3):
            raise ValueError("Invalid teacher latent reference")
        # Readout only. A camera correction before FK changes B's velocity
        # inputs and produced a fall in replay. Never write it into history.
        reference = position[-1].copy()
        if token_xy:
            reference[:2] = self.root_xy.update(reference, box, xy_stamp, visual=visual)
        elif getattr(self, "root_xy", None) is not None:
            reference[:2] = self.root_xy.update(reference, box, sample_time)
        self.last_state = dict(root_position=reference.copy(), root_quaternion=quaternion[-1].copy(),
                               dof=dof[-1].copy(), state=obs[-1].copy(), privileged_state=privileged[-1].copy())
        if getattr(self, "root_xy", None) is not None:
            self.last_state["xy_readout"] = self.root_xy.mode
            self.last_state["xy_disabled"] = self.root_xy.disabled
            self.last_state["xy_bad_frames"] = self.root_xy.bad_frames
        self.timings.append((decoded - began, time.monotonic() - decoded))
        return z, reference, quaternion[-1].copy()


class TeacherWorkerMixin:
    SUPPORTED_VARIANTS = ("teacher",)
    STRIDE = 1
    CONTEXT_STRIDE = 4

    def __init__(self, *args, teacher_joint=False, teacher_angular=False,
                 teacher_valid_dt=False, xy_config=None, **kwargs):
        # Both worker types construct the decoder during super().__init__.
        self._teacher_options = dict(teacher_joint=teacher_joint, teacher_angular=teacher_angular,
                                     teacher_valid_dt=teacher_valid_dt, xy_config=xy_config)
        super().__init__(*args, **kwargs)

    def process(self, source, *, finalize=True, on_frame=None):
        # VisionBackend.finish() uses an empty tuple for the EOF-only call.
        eof_only = isinstance(source, tuple) and not source
        if finalize and not eof_only and getattr(self.head, "root_xy", None) is not None:
            # The ordinary offline loader backfills prior frames using a future box.
            raise ValueError("XY calibration requires live capture or live replay")
        for batch in super().process(source, finalize=finalize, on_frame=on_frame):
            publisher = getattr(self, "reference_publisher", None)
            if publisher is not None:
                sample, z, eof = batch[-1]
                publisher.publish(sample, self.head.last_state if z is not None else None,
                                  self.session_id, eof=eof,
                                  reset_id=getattr(self, 'visual_reset_id', None),
                                  reset_at=getattr(self, 'visual_reset_at', None))
            yield batch

    def editable_fields(self, sample):
        """Return the emitted B inputs and same-frame G1 pose, never redo FK or B.

        Before startup alignment, metres are image-right, away from camera, up.
        Only XYZ reflects optional token readout. Raw B velocities remain those
        used for z. MuJoCo qpos uses wxyz and absolute UFO XML angles in radians.
        """
        latest = self.last_output_sample
        data = self.head.last_state
        if (data is None or latest is None or self.head.last_index != latest.index
                or sample.source_frame_id != latest.source_frame_id
                or sample.captured_at != latest.captured_at
                or (not sample.held and sample.index != latest.index)):
            raise ValueError("Teacher state/z frame mismatch")
        adapter = self.head.adapter
        angles = np.empty(29, dtype=np.float32)
        angles[adapter.mapping] = data["dof"]
        qpos = np.concatenate((data["root_position"], data["root_quaternion"],
                               angles[adapter.target_indices]))
        xy = getattr(self.head, "root_xy", None)
        xy_valid = (not sample.held and getattr(xy, "uses_visual", False)
                    and getattr(xy, "updated", False) and xy.stamp == sample.captured_at)
        return dict(qpos=qpos, state=data["state"], privileged_state=data["privileged_state"],
                    xy_valid=bool(xy_valid))

    def _load_head(self):
        return TeacherDecoderB(self.bundle, self.device, **self._teacher_options)

    def _warm_head(self):
        self.head.reset()
        opts = {}
        if getattr(self.head, "root_xy", None) is not None:
            opts["image_size"] = self.head.root_xy.size
        self.head.compute(self.torch.zeros(1024, device=self.device), 0., **opts)
        self.head.timings.pop()
        self.head.reset()

    def reset_stream(self):
        super().reset_stream()
        self.head.reset()

    def _consume(self, frame, feature):
        source_time = frame.source_time if frame.source_time is not None else frame.index / 30.
        index = int(np.ceil(source_time * 30 - 1e-6))
        if self.last_sample is not None and index - self.last_sample.index - 1 > self.MAX_GAP:
            self.reset_stream()
            self.resets += 1
        feature = self.torch.as_tensor(feature, device=self.device, dtype=self.torch.float32)
        if self.last_sample is None:
            # Match the example's initial left padding without waiting 50 frames.
            # These are internal history slots; only the real latest sample is sent.
            for i in range(index - self.WINDOW + 1, index):
                self._append(Sample(i, frame.index, i / 30., frame.captured_at, feature))
        if getattr(self.head, "root_xy", None) is not None:
            self._xy_image_size = (frame.rgb.shape[1], frame.rgb.shape[0])
            self._xy_box = self.detected_box
        return FastVisionWorker._consume(self, frame, feature)

    def _remember_context(self):
        FastVisionWorker._remember_context(self)

    def _window_u(self):
        if isinstance(self, FastVisionWorker):
            return FastVisionWorker._window_u(self)
        x = self.torch.stack([s.feature for s in self.samples])[None]
        context = mask = None
        if self.context:
            context = self.torch.zeros(1, 2 * self.CONTEXT, 1024, device=self.device)
            mask = self.torch.zeros(1, 2 * self.CONTEXT, dtype=self.torch.bool, device=self.device)
            context[0, :len(self.context)] = self.torch.stack(list(self.context))
            mask[0, :len(self.context)] = True
        with self.torch.inference_mode():
            u = self.frontend(x, context_kv=None if context is None else {"img_kv": context},
                              window_mask=mask, return_motion_feature=True).reshape(self.WINDOW, 1024)
        return u.float(), x

    def _window_results(self, count=None):
        began = time.monotonic()
        u, _ = self._window_u()
        self.tcam_seconds.append(time.monotonic() - began)
        began = time.monotonic()
        sample = self.samples[-1]
        opts = {}
        if getattr(self.head, "velocity", {}).get("valid_dt"):
            opts["captured_at"] = sample.captured_at
        if getattr(self.head, "root_xy", None) is not None:
            opts.update(box=self._xy_box, image_size=self._xy_image_size)
            if getattr(self.head.root_xy, "uses_visual", False):
                opts.update(visual=sample.feature, captured_at=sample.captured_at)
        z, position, quaternion = self.head.compute(u[-1], sample.sample_time, **opts)
        self.backend_seconds.append(time.monotonic() - began)
        from . import ufo_trace as trace
        if trace.enabled and getattr(self.head, "timings", None):
            decode_s, state_b_s = self.head.timings[-1]
            trace.mark("teacher", frame=sample.source_frame_id, capture=sample.captured_at,
                       tcam_host_s=self.tcam_seconds[-1], decode_host_s=decode_s, state_b_s=state_b_s)
        self.last_root_reference = (sample.index, position, quaternion)
        self.last_emitted = sample.index
        self.last_output_sample = sample
        self.result_count += 1
        if hasattr(self, "_processed_end"):
            self._processed_end = time.monotonic()
        return [(sample, z, False)]

    def _finish_metrics(self):
        backend = self.backend_seconds
        super()._finish_metrics()
        self.backend_seconds = backend  # B runs on CPU: retain wall-clock head timing.

    def _extra_metrics(self):
        metrics = super()._extra_metrics()
        metrics.update(teacher_algorithm="causal-latest-decoder-raw-state-B",
                       teacher_window_frames=self.WINDOW, teacher_future_frames=0,
                       teacher_startup_padding="first-feature-and-pose",
                       teacher_motion_history="past-predictions-held-on-skips",
                       teacher_explicit_state_dim=64, teacher_privileged_state_dim=463,
                       teacher_head_dtype="torch.float32", teacher_B_provider="CPUExecutionProvider",
                       teacher_contact_enabled=False, teacher_ik_enabled=False, teacher_postprocess="none",
                       teacher_source=str(self.bundle.ROOT), output_stride="latest processed image")
        if getattr(self.head, "root_xy", None) is not None:
            metrics.update(teacher_postprocess="fixed_camera_xy_readout_only",
                           teacher_xy_disabled=self.head.root_xy.disabled)
        if getattr(self.head, "velocity", None):
            metrics["teacher_velocity"] = dict(self.head.velocity)
        if self.head.timings:
            values = np.asarray(self.head.timings)
            for i, name in enumerate(("decode", "state_B")):
                metrics[f"teacher_{name}_p95_s"] = float(np.percentile(values[:, i], 95))
        return metrics


class TeacherVisionWorker(TeacherWorkerMixin, VisionWorker):
    pass


class FastTeacherVisionWorker(TeacherWorkerMixin, FastVisionWorker):
    pass
