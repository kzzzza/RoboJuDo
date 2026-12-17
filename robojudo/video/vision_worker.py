"""Bounded RGB-to-z streaming worker shared by MuJoCo and G1 Real."""

from robojudo.video.stream_io import wait_for_control, packet_sender

import importlib.util
import json
import secrets
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import ufo_trace as trace
from .latent_packet import ROOT_VARIANTS, encode_packet
from .vision_source import CameraPreview, LatestFrameSource, camera_frames, replay_video


def _load_bundle(root: Path):
    root = root.resolve()
    if not (root / "package.json").is_file():
        raise FileNotFoundError(f"Missing model package: {root}")
    sys.path.insert(0, str(root / "code"))
    spec = importlib.util.spec_from_file_location("rgb_bfm_bundle_pipeline", root / "pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Sample:
    index: int
    source_frame_id: int
    sample_time: float
    captured_at: float
    feature: object  # NumPy in the legacy path, GPU tensor in the accelerated path
    held: bool = False


class VisionWorker:
    SUPPORTED_VARIANTS = ("tcn", "tcn-gru")
    WINDOW = 50
    STRIDE = 4
    CONTEXT = 8
    MAX_GAP = 49  # one window can reconstruct at most fifty missing samples
    PERSON_LOSS_FRAMES = 10

    def __init__(self, packages: Path, variant: str, device: str):
        if variant not in self.SUPPORTED_VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.device = device
        self.packages = Path(packages).expanduser().resolve()
        self.bundle = _load_bundle(self.packages / "original_pipeline")
        import torch
        torch.set_num_threads(1)
        self.torch = torch
        self.detector = self._load_detector()
        self.visual = self._load_visual()
        self.frontend = self._load_frontend()
        self.head = self._load_head()
        self.last_box = None
        self.detected_box = None
        self.missing_boxes = 0
        self.person_loss_reported = False
        self.reset_stream()
        self.feature_seconds = deque(maxlen=4096)
        self.tcam_seconds = deque(maxlen=4096)
        self.backend_seconds = deque(maxlen=4096)
        self.capture_to_send = deque(maxlen=4096)
        self.send_intervals = deque(maxlen=4096)
        self.frame_count = 0
        self.first_capture_time = None
        self.first_send_time = None
        self.last_send_time = None
        self.result_count = 0
        self.packets_sent = 0
        self.latent_packets_sent = 0
        self.send_failures = 0
        self.gap_samples = 0
        self.samples_skipped = 0
        self.resets = 0
        self.sent_ids = []
        self.sent_z = []
        self.sent_times = []

    def _load_head(self):
        if self.variant == "tcn-gru":
            try:
                from .model_assets import load_root_head
            except ImportError:
                from model_assets import load_root_head
            return load_root_head(self.device)
        else:
            student = self.packages / f"{self.variant}_pipeline"
            spec = importlib.util.spec_from_file_location("rgb_bfm_uz_head", student / "code/uz_head.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            payload = self.torch.load(student / "models/distilled_head.pt", map_location="cpu", weights_only=True)
            kind = "causal_tcn"
            if payload["model_config"]["kind"] != kind:
                raise ValueError(f"Expected {kind} head in {student}")
            head = module.UZHead(**payload["model_config"]).to(self.device).eval()
            head.load_state_dict(payload["state_dict"], strict=True)
            return head

    def _load_visual(self):
        return self.bundle.load_visual(self.device)

    def _load_detector(self):
        from ultralytics import YOLO

        return YOLO(str(self.bundle.ROOT / "models/yolov8x.pt"))

    def _load_frontend(self):
        return self.bundle.load_frontend(self.device)

    def _finish_metrics(self):
        pass

    def _extra_metrics(self):
        return {"vision_profile": "legacy"}

    def reset_stream(self):
        self._last_valid_reference = None
        self.root_head_state = None
        self.last_root_reference = None
        self.session_id = secrets.randbits(64)
        self.samples = deque(maxlen=self.WINDOW)
        self.context = deque(maxlen=self.CONTEXT)
        self.tcn_history = deque(maxlen=14)
        self.total_samples = 0
        self.last_window_total = 0
        self.last_sample = None
        self.last_emitted = -1
        self.last_output_sample = None

    def reset_for_calibration(self):
        self.reset_stream()
        self.last_box = self.detected_box = None
        self.missing_boxes = self._missing_frames = 0
        self.person_loss_reported = False
        for tracker in getattr(getattr(getattr(self, 'detector', None), 'predictor', None), 'trackers', ()):
            tracker.reset()
        self.resets += 1

    def _feature(self, frame, *, allow_missing=False):
        import cv2

        self.detected_box = None
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        result = self.detector.track(bgr, device=self.device, persist=True, conf=0.5,
                                     classes=[0], verbose=False)[0]
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        if len(boxes):
            area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            self.last_box = boxes[int(np.argmax(area))].astype(np.float32)
            self.detected_box = self.last_box.copy()
            self.missing_boxes = 0
        else:
            self.missing_boxes += 1
            if allow_missing:
                # Live control must not run HMR2 on an empty crop using a stale box.
                self.last_box = None
                return None
            if self.last_box is None:
                return None
            if self.missing_boxes > 5:
                raise RuntimeError(f"No person detected at frame {frame.index}")
        return self._visual_feature(frame, self.last_box)

    def _visual_feature(self, frame, box):
        import cv2
        from lib.util.hmr2_preprocess import get_bbx_xys_from_xyxy, prepare_crops

        half = cv2.resize(frame.rgb, (frame.rgb.shape[1] // 2, frame.rgb.shape[0] // 2))
        square = get_bbx_xys_from_xyxy(self.torch.from_numpy(box[None]), base_enlarge=1.2)
        crop = prepare_crops(half[None], square, image_scale=0.5).to(self.device)
        with self.torch.inference_mode():
            feature = self.visual({"img": crop})[0].detach().cpu().numpy()
        value = np.asarray(feature, dtype=np.float32)
        if value.shape != (1024,) or not np.isfinite(value).all():
            raise ValueError("Invalid HMR2 feature")
        return value

    def _window_u(self):
        features = np.stack([item.feature for item in self.samples]).astype(np.float32)
        x = self.torch.from_numpy(features[None]).to(self.device)
        context = mask = None
        if self.context:
            # The checkpoint has 8 past + 8 future attention slots. Only fill
            # the past slots; never ask it for a window that has not arrived.
            values = np.zeros((1, self.CONTEXT * 2, 1024), dtype=np.float32)
            valid = np.zeros((1, self.CONTEXT * 2), dtype=bool)
            history = list(self.context)
            values[0, :len(history)] = history
            valid[0, :len(history)] = True
            context = {"img_kv": self.torch.from_numpy(values).to(self.device)}
            mask = self.torch.from_numpy(valid).to(self.device)
        with self.torch.inference_mode():
            u = self.frontend(x, context_kv=context, window_mask=mask,
                              return_motion_feature=True).reshape(self.WINDOW, 1024)
        self.context.append(features.mean(axis=0))
        value = u.detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError("Invalid TCAM motion feature")
        return value, x

    def _window_results(self, count=None):
        count = self.STRIDE if count is None else count
        began = time.monotonic()
        u, x = self._window_u()
        self.tcam_seconds.append(time.monotonic() - began)
        current = list(self.samples)[-count:]
        if self.variant == "tcn-gru":
            return self._root_results(u, count)
        began = time.monotonic()
        new_u = u[-count:]
        if not self.tcn_history:
            self.tcn_history.extend(u[-count - 14:-count])
        history = list(self.tcn_history)
        values = np.zeros((14 + count, 1024), dtype=np.float32)
        valid = np.zeros((14 + count,), dtype=bool)
        values[14 - len(history):14] = history
        valid[14 - len(history):14] = True
        values[14:] = new_u
        valid[14:] = True
        with self.torch.inference_mode():
            z = self.head(self.torch.from_numpy(values[None]).to(self.device),
                          self.torch.from_numpy(valid[None]).to(self.device))[0, -count:]
        self.tcn_history.extend(new_u)
        latent = z.detach().cpu().numpy().astype(np.float32)
        self.backend_seconds.append(time.monotonic() - began)
        if latent.shape != (count, 256) or not np.isfinite(latent).all():
            raise ValueError("Invalid streaming z")
        self.last_emitted = current[-1].index
        self.last_output_sample = current[-1]
        self.result_count += len(current)
        return [(sample, value, False) for sample, value in zip(current, latent)]

    def _root_results(self, u, count):
        import torch
        new_u = torch.as_tensor(u[-count:], device=self.device, dtype=torch.float32)[None]
        dt = torch.full(new_u.shape[:2], 1/30, device=self.device)
        if self.root_head_state is None:
            dt[:, 0] = 0
        with torch.inference_mode():
            out = self.head(new_u, dt=dt, state=self.root_head_state)
        self.root_head_state = out["state"]
        z = out["z"][0, -1].float().cpu().numpy().copy()
        position = out["root_position"][0, -1].float().cpu().numpy().copy()
        quat = out["root_quaternion_wxyz"][0, -1].float().cpu().numpy().copy()
        if (z.shape != (256,) or not np.isfinite(z).all() or not np.isclose(np.linalg.norm(z), 16, atol=1e-3)
                or not np.isfinite(position).all() or not np.isfinite(quat).all() or abs(np.linalg.norm(quat)-1) > 1e-3):
            raise ValueError("Invalid TCN-GRU reference")
        sample = self.samples[-1]
        self.last_root_reference = (sample.index, position, quat)
        self.last_emitted = sample.index
        self.last_output_sample = sample
        self.result_count += 1
        return [(sample, z, False)]

    def _append(self, sample):
        self.samples.append(sample)
        self.last_sample = sample
        self.total_samples += 1

    def _consume(self, frame, feature):
        source_time = frame.source_time
        if source_time is None:
            source_time = frame.index / 30.0
        # The sample time must never precede the source frame it uses.
        index = int(np.ceil(source_time * 30 - 1e-6))
        if self.last_sample is not None and index <= self.last_sample.index:
            return []
        if self.last_sample is not None and index - self.last_sample.index - 1 > self.MAX_GAP:
            self.reset_stream()
            self.resets += 1
        if self.last_sample is not None:
            previous = self.last_sample
            for missing in range(previous.index + 1, index):
                self.gap_samples += 1
                self._append(Sample(
                    missing, previous.source_frame_id, missing / 30.0,
                    previous.captured_at, previous.feature))
        self._append(Sample(index, frame.index, index / 30.0, frame.captured_at, feature))
        if len(self.samples) < self.WINDOW:
            return []
        delta = self.total_samples - self.last_window_total
        if self.last_window_total and delta < self.STRIDE:
            return []
        self.last_window_total = self.total_samples
        if self.variant != "tcn-gru" and delta > self.STRIDE:
            # The newest four samples are useful; an older skipped batch must
            # not be replayed or silently entered into the TCN history.
            self.samples_skipped += delta - self.STRIDE
            self.tcn_history.clear()
        count = min(delta, self.WINDOW) if self.variant == "tcn-gru" else min(delta, self.STRIDE)
        return self._window_results(count=count)

    def process(self, source, *, finalize=True, on_frame=None):
        pending = []
        for frame in source:
            reset_server = getattr(self, 'reset_server', None)
            if reset_server:
                if reset_server.poll(self):
                    pending.clear()
                if frame.captured_at < reset_server.cutoff:
                    continue
            self.frame_count += 1
            if self.first_capture_time is None:
                self.first_capture_time = frame.captured_at
            began = time.monotonic()
            if trace.enabled:
                trace.mark("vision", at=began, frame=frame.index, capture=frame.captured_at)
            feature = self._feature(frame, allow_missing=not finalize)
            self.feature_seconds.append(time.monotonic() - began)
            if trace.enabled:
                trace.mark("feature_return", frame=frame.index, capture=frame.captured_at,
                           found=feature is not None)
            if on_frame is not None and not on_frame(frame, self.detected_box):
                break
            if feature is None:
                if not finalize:
                    pending.clear()
                    self._missing_frames = getattr(self, "_missing_frames", 0) + 1
                    self.detection_misses = getattr(self, "detection_misses", 0) + 1
                    source_time = frame.source_time if frame.source_time is not None else frame.index / 30.0
                    index = int(np.ceil(source_time * 30 - 1e-6))
                    if self._missing_frames < self.PERSON_LOSS_FRAMES:
                        cached = self._last_valid_reference
                        if cached is not None and index > self.last_emitted:
                            sample, value, root = cached
                            # Hold the complete last prediction. Do not run HMR,
                            # advance the model history, or invent a new capture.
                            held = replace(sample, index=index, sample_time=index / 30., held=True)
                            if root is not None:
                                self.last_root_reference = (index, root[1], root[2])
                            self.last_emitted = index
                            self.held_references = getattr(self, "held_references", 0) + 1
                            yield [(held, value.copy(), False)]
                        continue
                    if not self.person_loss_reported:
                        self.reset_stream()
                        self.resets += 1
                        self.person_loss_reported = True
                        source_time = frame.source_time
                        if source_time is None:
                            source_time = frame.index / 30.0
                        sample = Sample(int(np.ceil(source_time * 30 - 1e-6)), frame.index,
                                        source_time, frame.captured_at, np.zeros(1024, np.float32))
                        yield [(sample, None, False)]
                else:
                    pending.append(frame)
                continue
            self._missing_frames = 0
            self.person_loss_reported = False
            ready = [(old, self._visual_feature(old, self.last_box)) for old in pending]
            pending.clear()
            ready.append((frame, feature))
            for current, value in ready:
                batch = self._consume(current, value)
                if batch:
                    if not finalize:
                        sample, z, _ = batch[-1]
                        self._last_valid_reference = (sample, z.copy(), self.last_root_reference)
                    yield batch
        if not finalize:
            return
        if pending:
            raise RuntimeError("No person was detected in the video")
        if len(self.samples) == self.WINDOW:
            remainder = self.total_samples - self.last_window_total
            if remainder:
                batch = self._window_results(count=remainder)
                if batch:
                    yield batch
        if self.result_count == 0:
            raise ValueError("Streaming input needs at least 50 valid 30 Hz samples")
        else:
            # The last emitted latent is sufficient to signal EOF; no old
            # batch is replayed to the controller when the source closes.
            yield [(self.last_output_sample, None, True)]

    def run(self, *, video: str | None, camera: int | None, socket_path: str,
            metrics_path: str | None, output_dir: str | None = None,
            camera_backend: str = "opencv", show_camera: bool = False,
            show_detection_box: bool = False, tcp_host: str | None = None,
            tcp_port: int = 5541, healthcheck=None, preview=None, live_replay=False, camera_rotation=0,
            emit_root=False, emit_editable=False):
        if (video is None) == (camera is None):
            raise ValueError("Choose exactly one video or camera source")
        if camera is not None and output_dir:
            raise ValueError("--output-dir records finite videos only; live camera memory must stay bounded")
        if show_detection_box and (video is not None or not show_camera):
            raise ValueError("Detection boxes require a camera preview")
        if emit_editable:
            if self.variant != "teacher" or not emit_root:
                raise ValueError("Editable references require --variant teacher --emit-root")
            # The offline video path can backfill a missing detection from a future frame.
            live_replay = True
        if emit_root and (self.variant not in ROOT_VARIANTS or tcp_host is not None):
            raise ValueError("Root packets require a root-capable backend over a local socket")
        raw_source = replay_video(video) if video is not None else camera_frames(
            camera, backend=camera_backend, rotation=camera_rotation)
        endpoint = Path(socket_path)
        wait_for_control(endpoint, tcp_host)
        source = LatestFrameSource(raw_source)
        owns_preview = preview is None
        if show_camera and preview is None:
            preview = CameraPreview(show_detection_box=show_detection_box)

        def on_frame(frame, detected_box):
            if healthcheck is not None:
                healthcheck()
            return preview.show(frame, detected_box) if preview is not None else True

        network_sender = None
        last_z = None
        try:
            with packet_sender(endpoint, tcp_host, tcp_port) as (transmit, network_sender):
                for batch in self.process(source, finalize=video is not None and not live_replay,
                                          on_frame=on_frame if preview is not None or healthcheck is not None else None):
                    for sample, z, _ in batch:
                        if z is not None:
                            last_z = z
                            if output_dir:
                                self.sent_ids.append(sample.index)
                                self.sent_z.append(z.copy())
                                self.sent_times.append(sample.sample_time)
                    sample, z, eof = batch[-1]
                    person_lost = z is None and not eof
                    if person_lost:
                        last_z = None
                        z = np.zeros(256, dtype=np.float32)
                    else:
                        z = last_z if z is None else z
                    if z is None:
                        continue
                    try:
                        root_fields = {}
                        if emit_root:
                            if person_lost:
                                root_fields = dict(root_position=np.zeros(3), root_quaternion=np.array([1., 0., 0., 0.]))
                            elif self.last_root_reference is None or self.last_root_reference[0] != sample.index:
                                raise ValueError("Root/z frame mismatch")
                            else:
                                _, position, quaternion = self.last_root_reference
                                root_fields = dict(root_position=position, root_quaternion=quaternion)
                        if emit_editable and not person_lost:
                            root_fields.update(self.editable_fields(sample))
                        packet = encode_packet(self.variant, sample.index, sample.captured_at, z,
                                               eof=eof, session_id=self.session_id,
                                               source_frame_id=sample.source_frame_id,
                                               sample_time=sample.sample_time,
                                               produced_time=time.monotonic(),
                                               person_lost=person_lost, held=sample.held, **root_fields)
                        if trace.enabled:
                            from .latent_packet import decode_packet
                            traced = decode_packet(packet)
                            trace.packet("ready", traced, at=traced.produced_time)
                        transmit(packet)
                        if trace.enabled:
                            trace.packet("enqueue" if network_sender is not None else "send", traced)
                        self.packets_sent += 1
                        sent_at = time.monotonic()
                        if not person_lost and not sample.held and any(value is not None for _, value, _ in batch):
                            self.latent_packets_sent += 1
                            if self.first_send_time is None:
                                self.first_send_time = sent_at
                            if self.last_send_time is not None:
                                self.send_intervals.append(sent_at - self.last_send_time)
                            self.last_send_time = sent_at
                            self.capture_to_send.append(sent_at - sample.captured_at)
                    except OSError:
                        self.send_failures += 1
        except KeyboardInterrupt:
            if video is not None:
                raise
        finally:
            source.close()
            if preview is not None and owns_preview:
                preview.close()
        if output_dir:
            target = Path(output_dir)
            target.mkdir(parents=True, exist_ok=True)
            np.save(target / "frame_id.npy", np.asarray(self.sent_ids, dtype=np.int64))
            np.save(target / "z.npy", np.asarray(self.sent_z, dtype=np.float32).reshape(-1, 256))
            np.save(target / "timestamps.npy", np.asarray(self.sent_times, dtype=np.float64))
        if metrics_path:
            self._finish_metrics()
            def percentile(values, p):
                return float(np.percentile(values, p)) if values else None

            data = {"variant": self.variant, "frames_read": self.frame_count,
                    "capture_frames_dropped": source.dropped,
                    "missing_samples_reused": self.gap_samples,
                    "samples_skipped": self.samples_skipped,
                    "stream_resets": self.resets,
                    "person_loss_frames": self.PERSON_LOSS_FRAMES,
                    "detection_misses": getattr(self, "detection_misses", 0),
                    "held_references": getattr(self, "held_references", 0),
                    "latents_emitted": self.result_count,
                    "packets_sent": self.packets_sent,
                    "first_output_wait_s": (None if self.first_send_time is None else
                                            self.first_send_time - self.first_capture_time),
                    "output_rate_hz": (None if self.latent_packets_sent < 2 else
                                       (self.latent_packets_sent - 1) / (self.last_send_time - self.first_send_time)),
                    "socket_send_failures": self.send_failures,
                    "tcp_packets_sent": network_sender.sent if network_sender is not None else None,
                    "frames_dropped": source.dropped,
                    "feature_p50_s": percentile(self.feature_seconds, 50),
                    "feature_p95_s": percentile(self.feature_seconds, 95),
                    "tcam_p50_s": percentile(self.tcam_seconds, 50),
                    "tcam_p95_s": percentile(self.tcam_seconds, 95),
                    "backend_p50_s": percentile(self.backend_seconds, 50),
                    "backend_p95_s": percentile(self.backend_seconds, 95),
                    "window_inference_p50_s": percentile(self.tcam_seconds, 50),
                    "window_inference_p95_s": percentile(self.tcam_seconds, 95),
                    "capture_to_send_p50_s": percentile(self.capture_to_send, 50),
                    "capture_to_send_p95_s": percentile(self.capture_to_send, 95)}
            if self.variant == "tcn-gru":
                data["head_dtype"] = str(next(self.head.parameters()).dtype)
            data["reference_protocol"] = "RZ04" if emit_editable else ("RZ03" if emit_root else "RZ02")
            data["update_interval_p50_s"] = percentile(self.send_intervals, 50)
            data["update_interval_p95_s"] = percentile(self.send_intervals, 95)
            data.update(self._extra_metrics())
            Path(metrics_path).write_text(json.dumps(data, indent=2) + "\n")
        return self.result_count
