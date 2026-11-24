"""Causal RGB to UFO reference adapter for the verified TRAM G1 kit."""

from robojudo.video.stream_io import wait_for_control, packet_sender

import json
import secrets
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from .latent_packet import TRAM_MAX_AGE_S, encode_packet
from .tram_assets import TRAM_SMPL, TRAM_VIMO, resolve_tram_b_model, verify_tram
from .vision_source import CameraPreview, LatestFrameSource, camera_frames, replay_video

FPS = 30.0
WINDOW = 16


class TramCalibration:
    """Fixed camera coordinates in the actual RGB input pixel grid."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            fields = {"img_focal": (), "img_center": (2,), "world_cam_R": (3, 3), "world_cam_T": (3,)}
            values = {}
            for name, shape in fields.items():
                if name not in data:
                    raise ValueError(f"TRAM calibration is missing {name}")
                value = np.asarray(data[name], dtype=np.float64)
                if value.shape == (1, *shape):
                    value = value[0]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"TRAM streaming requires fixed-camera {name} with shape {shape}")
                values[name] = value
            self.image_size = None
            self.camera_serial = str(data["camera_serial"].item()) if "camera_serial" in data else None
            if "image_size" in data:
                size = np.asarray(data["image_size"], dtype=np.float64)
                if (
                    size.shape != (2,)
                    or not np.isfinite(size).all()
                    or np.any(size <= 0)
                    or np.any(size != np.rint(size))
                ):
                    raise ValueError("TRAM calibration image_size must be [width, height] in pixels")
                self.image_size = tuple(size.astype(int))
            self.raw_camera_matrix = None
            self.distortion = None
            if "raw_camera_matrix" in data or "distortion_coefficients" in data:
                if not {"raw_camera_matrix", "distortion_coefficients"}.issubset(data.files):
                    raise ValueError("TRAM rectification requires both raw_camera_matrix and distortion_coefficients")
                self.raw_camera_matrix = np.asarray(data["raw_camera_matrix"], dtype=np.float64)
                self.distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64)
                matrix = self.raw_camera_matrix
                if (self.image_size is None or matrix.shape != (3, 3)
                    or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
                    or not np.allclose(matrix[2], [0, 0, 1]) or matrix[0, 1] != 0 or matrix[1, 0] != 0
                    or self.distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
                    or not np.isfinite(self.distortion).all()):
                    raise ValueError("Invalid TRAM rectification intrinsics or image_size")
        self._rectification_maps = None
        self.focal = np.float32(values["img_focal"])
        self.center = values["img_center"].astype(np.float32)
        self.rotation = values["world_cam_R"]
        self.translation = values["world_cam_T"]
        if self.focal <= 0 or not np.isfinite(self.focal) or not np.isfinite(self.center).all():
            raise ValueError("Invalid TRAM camera intrinsics")
        if not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=2e-4) or not np.isclose(
            np.linalg.det(self.rotation), 1.0, atol=2e-4
        ):
            raise ValueError("TRAM world_cam_R must be a proper camera-to-world rotation")

    def check_frame(self, rgb):
        height, width = rgb.shape[:2]
        if self.image_size is not None and self.image_size != (width, height):
            raise ValueError(f"TRAM calibration image_size {self.image_size} differs from RGB size {(width, height)}")
        if not (0 <= self.center[0] < width and 0 <= self.center[1] < height):
            raise ValueError("TRAM principal point is outside the RGB image")

    def rectify(self, rgb):
        """Map raw RGB into the calibrated pinhole grid; legacy files are unchanged."""
        self.check_frame(rgb)
        if self.raw_camera_matrix is None:
            return rgb
        import cv2

        if self._rectification_maps is None:
            target = np.array([[self.focal, 0, self.center[0]],
                               [0, self.focal, self.center[1]], [0, 0, 1]], dtype=np.float64)
            self._rectification_maps = cv2.initUndistortRectifyMap(
                self.raw_camera_matrix, self.distortion, None, target, self.image_size, cv2.CV_32FC1
            )
        return cv2.remap(rgb, *self._rectification_maps, interpolation=cv2.INTER_LINEAR)


class TramVisionWorker:
    """Each reference uses the current RGB frame and at most 15 prior crops."""

    def __init__(self, root, calibration, b_model, device, *, cache_dir, profile, hmr_backend, detector_backend,
                 extrinsics_mode="static"):
        import torch

        from .tram_accel import make_tram_detector, window_hmr
        from .tram_causal_b import CausalEncoder
        from .tram_causal_pose import CausalPose
        from .tram_compat import import_legacy_chumpy

        if hmr_backend == "tensorrt":
            raise ValueError("TRAM ViMo uses its own Torch backend. Use --hmr-backend auto or torch for TRAM")
        began = time.monotonic()
        if extrinsics_mode not in ("static", "online-fixed", "auto-fixed"):
            raise ValueError("Unknown TRAM extrinsics mode")
        self.auto_calibration = None
        if extrinsics_mode == "auto-fixed":
            from .tram_auto_camera import AutoFixedCalibration

            if calibration is not None:
                raise ValueError("TRAM auto-fixed does not accept a calibration file")
            self.auto_calibration = AutoFixedCalibration()
        self.calibration = self.auto_calibration if self.auto_calibration is not None else TramCalibration(calibration)
        self.extrinsics_mode = extrinsics_mode
        self.current_camera_pose = None
        torch.set_num_threads(1)
        root = verify_tram(root)
        b_model = resolve_tram_b_model(b_model)
        import_legacy_chumpy()
        # The supplied inference kit uses flat imports and its own `lib`.
        # This worker runs in the dedicated vision process, without loading RGB-BFM.
        if "lib" in sys.modules:
            raise RuntimeError("TRAM must start in a fresh vision process without another frontend's lib")
        sys.path.insert(0, str(root))
        from bbox_detector import TrackUnavailable
        from bridge import G1CommandStream
        from final_track import SMPLFootHeights, StaticHead
        from online_static import G1Feet
        from teacher_pose import world_pose
        from video_input import preprocess_rgb
        from vision import Teacher, capture_window, load_hmr

        snapshot = root / "teacher/run_snapshot"
        hmr = load_hmr(
            snapshot,
            root / TRAM_VIMO,
            snapshot / "configs/config_beyondretarget_motion_g1.yaml",
            device=device,
            project_root=root / "assets/tram",
        )
        accelerated = profile != "legacy"
        self.image_device = device if accelerated and torch.device(device).type == "cuda" else None
        self.hmr = window_hmr(hmr, accelerated=accelerated)
        self.detector = make_tram_detector(root, device, cache_dir, detector_backend, accelerated=accelerated)
        self.teacher = Teacher(device=device)
        self.static = StaticHead(device=device)
        self.feet = SMPLFootHeights(root / TRAM_SMPL)
        self.pose = CausalPose(
            G1Feet(snapshot / "assets/robot/g1_mocap_29dof.xml", root / "control/robot/meshes"), fps=FPS
        )
        self.encoder = CausalEncoder(G1CommandStream(root / "control", b_model=b_model))
        self.capture_window = capture_window
        self.preprocess_rgb = preprocess_rgb
        self.world_pose = world_pose
        self.track_unavailable = TrackUnavailable
        self.inference_mode = torch.inference_mode
        self.samples = deque(maxlen=WINDOW)
        self.timing = {key: deque(maxlen=4096) for key in ("detector", "vimo", "postprocess", "capture_to_send")}
        self.load_s = time.monotonic() - began
        self.detected_box = None
        print(f"TRAM causal: {self.hmr.backend}, YOLOv8x={self.detector.backend}, past window={WINDOW}", flush=True)
        print(f"TRAM camera extrinsics: {self.extrinsics_mode}", flush=True)
        if self.auto_calibration is not None:
            print("TRAM auto-fixed: keep camera fixed; stand upright with both feet on the floor and "
                  "full body visible for initialization. Intrinsics and floor are approximate.", flush=True)

    def reset(self):
        self.samples.clear()
        self.hmr.reset()
        self.detector.reset()
        self.pose.reset()
        self.encoder.reset()
        self.detected_box = None
        self.current_camera_pose = None
        if self.auto_calibration is not None:
            self.auto_calibration.reset()

    def _decode_latest(self, features):
        import torch

        # The trained joint head is row-wise. Only materialize the last row,
        # including its image-conditioned yaw, from the past-only ViMo window.
        row = {key: value[-1:].float() for key, value in features.items()}
        q = self.teacher.head(row)[0]
        packed = (
            torch.cat(
                (
                    q,
                    row["trans_full"][0],
                    row["pred_rotmat"][0, 0, :2].flatten(),
                    row["pred_shape"][0],
                    row["pred_pose"][0],
                )
            )
            .cpu()
            .numpy()
        )
        joints, trans, rot6d, shape, pose = np.split(packed, [29, 32, 38, 48])
        raw = dict(dof=joints, root_pos=trans, root_rot_6d=rot6d, pred_trans=trans, pred_shape=shape, pred_pose=pose)
        cal = self.calibration
        if self.auto_calibration is not None and not self.auto_calibration.ready:
            if not self.auto_calibration.observe(raw, self.world_pose, self.feet):
                return None
            print("TRAM auto-fixed initialized; fixed camera estimate: "
                  + json.dumps(self.auto_calibration.report()), flush=True)
        measured = self.current_camera_pose if self.auto_calibration is None else None
        rotation, translation = ((cal.rotation, cal.translation) if measured is None
                                 else (measured.rotation, measured.translation))
        world = self.world_pose(raw, rotation, translation)
        probability = self.static(row["decoder_layer6"], row["motion_hidden"])[0]
        sole_z = self.feet(raw, rotation, translation)
        return world, probability, sole_z

    def push(self, frame):
        self.calibration.check_frame(frame.rgb)
        self.current_camera_pose = frame.camera_pose
        start = time.perf_counter()
        self.detected_box = self.detector.box(frame.rgb)
        now = time.perf_counter()
        self.timing["detector"].append(now - start)
        crop = self.preprocess_rgb(frame.rgb, self.detected_box)
        crop.update(img_focal=self.calibration.focal, img_center=self.calibration.center)
        if self.image_device is not None:
            import torch

            # Upload a crop once. Adjacent windows share these exact images as
            # well as their ViT features, without copying 15 RGB crops over PCIe.
            crop["img"] = torch.from_numpy(crop["img"]).to(self.image_device)
        self.samples.append(crop)
        with self.inference_mode():
            if len(self.samples) < WINDOW:
                self.hmr.prime_crop(crop["img"])
                self.timing["vimo"].append(time.perf_counter() - now)
                return None
            batch = {key: np.stack([sample[key] for sample in self.samples]) for key in crop if key != "img"}
            images = [sample["img"] for sample in self.samples]
            batch["img"] = torch.stack(images) if self.image_device is not None else np.stack(images)
            features = self.capture_window(self.hmr, batch)
            decoded = self._decode_latest(features)
            after_vimo = time.perf_counter()
            self.timing["vimo"].append(after_vimo - now)
            if decoded is None:
                return None
            pose, prob, soles = decoded
            # PTS is used for video, host acquisition time for a live camera.
            timestamp = frame.source_time if frame.source_time is not None else frame.captured_at
            result = self.encode_pose(pose, timestamp, prob, soles)
            self.timing["postprocess"].append(time.perf_counter() - after_vimo)
            return result

    def encode_pose(self, pose, timestamp, probability, soles):
        """Postprocess one decoded pose; experimental consumers can retain lookahead."""
        pose = self.pose.push(pose, timestamp, probability, soles)
        return self.encoder.push(pose, timestamp)

    def run(
        self,
        *,
        video,
        camera,
        socket_path,
        metrics_path,
        output_dir=None,
        camera_backend="opencv",
        camera_rotation=0,
        preview=None,
        show_camera=False,
        show_detection_box=False,
        emit_root=False,
        tcp_host=None,
        tcp_port=5541,
        healthcheck=None,
    ):
        if (video is None) == (camera is None):
            raise ValueError("Choose exactly one video or camera source")
        if camera is not None and output_dir is not None:
            raise ValueError("TRAM --output-dir is for finite file replay only")
        if emit_root and tcp_host:
            raise ValueError("TRAM root packets require a local Unix socket")
        online_camera = self.extrinsics_mode == "online-fixed"
        if online_camera and (camera is None or camera_backend != "k4a" or camera_rotation != 0):
            raise ValueError("TRAM online-fixed requires a live unrotated k4a camera")
        endpoint = Path(socket_path)
        wait_for_control(endpoint, tcp_host)
        if preview is None and show_camera:
            preview = CameraPreview(show_detection_box=show_detection_box)
        if online_camera:
            from .k4a_fixed_pose import fixed_pose_frames

            frame_source = fixed_pose_frames(camera, self.calibration)
        else:
            frame_source = replay_video(video) if video else camera_frames(camera, backend=camera_backend,
                                                                          rotation=camera_rotation)
        source = LatestFrameSource(frame_source)
        session = secrets.randbits(64)
        frames = sent = failures = losses = stale = 0
        last_input = last_output = first_input_at = first_send = last_send = None
        recorded = []
        size = None
        camera_pose_samples = deque(maxlen=4096)
        last_pose_log = None
        try:
            with packet_sender(endpoint, tcp_host, tcp_port) as (transmit, sender):

                def send(frame, command=None, *, eof=False):
                    nonlocal failures
                    root = {}
                    if emit_root and command is not None:
                        root = dict(root_position=command.pose[:3], root_quaternion=command.pose[[6, 3, 4, 5]])
                    packet = encode_packet(
                        "tram",
                        frame.index,
                        frame.captured_at,
                        command.z if command is not None else np.zeros(256, np.float32),
                        source_frame_id=frame.index,
                        sample_time=frame.source_time or 0.0,
                        session_id=session,
                        person_lost=command is None,
                        eof=eof,
                        **root,
                    )
                    try:
                        transmit(packet)
                    except OSError:
                        failures += 1
                        return False
                    return True

                def lose(frame):
                    nonlocal last_input, last_output, session, losses
                    if last_input is None:
                        self.detected_box = None
                        return
                    send(frame)
                    losses += 1
                    session = secrets.randbits(64)
                    last_input = last_output = None
                    self.reset()

                for frame in source:
                    if healthcheck is not None:
                        healthcheck()
                    frame = replace(frame, rgb=self.calibration.rectify(frame.rgb))
                    if frame.camera_pose is not None:
                        pose = frame.camera_pose
                        camera_pose_samples.append(dict(frame_id=frame.index, device_time_s=pose.device_time_s,
                                                        gravity_updated=pose.gravity_updated,
                                                        height_source=pose.height_source, floor_points=pose.floor_points,
                                                        world_cam_R=pose.rotation.tolist(),
                                                        world_cam_T=pose.translation.tolist()))
                        if last_pose_log is None or pose.device_time_s - last_pose_log >= 5.:
                            print(f"TRAM online-fixed: gravity={'updated' if pose.gravity_updated else 'held'}; "
                                  f"height={pose.translation[1]:.4f}m ({pose.height_source}); "
                                  "horizontal origin/yaw=initial calibration", flush=True)
                            last_pose_log = pose.device_time_s
                    frames += 1
                    size = [int(frame.rgb.shape[1]), int(frame.rgb.shape[0])]
                    if first_input_at is None:
                        first_input_at = frame.captured_at
                    if last_input is not None and (
                        frame.index <= last_input.index
                        or not 0 < (frame.captured_at - last_input.captured_at) <= TRAM_MAX_AGE_S
                    ):
                        lose(frame)
                    command = None
                    if time.monotonic() - frame.captured_at > TRAM_MAX_AGE_S:
                        stale += 1
                        lose(frame)
                    else:
                        try:
                            command = self.push(frame)
                            last_input = frame
                        except self.track_unavailable:
                            lose(frame)
                    if preview is not None and not preview.show(frame, self.detected_box):
                        break
                    if command is None:
                        continue
                    now = time.monotonic()
                    if now - frame.captured_at > TRAM_MAX_AGE_S:
                        stale += 1
                        lose(frame)
                        continue
                    if output_dir is not None:
                        recorded.append((frame.index, command))
                    if send(frame, command):
                        sent += 1
                        self.timing["capture_to_send"].append(now - frame.captured_at)
                        last_output = frame, command
                        if first_send is None:
                            first_send = now
                        last_send = now
                if video is not None and last_output is not None:
                    send(*last_output, eof=True)
        except KeyboardInterrupt:
            pass
        finally:
            source.close()
            if preview is not None:
                preview.close()
            if output_dir is not None:
                target = Path(output_dir)
                target.mkdir(parents=True, exist_ok=True)
                commands = [command for _, command in recorded]
                np.save(target / "frame_id.npy", np.asarray([i for i, _ in recorded], dtype=np.int64))
                np.save(target / "timestamps.npy", np.asarray([c.timestamp_s for c in commands], dtype=np.float64))
                np.save(target / "z.npy", np.asarray([c.z for c in commands], dtype=np.float32).reshape(-1, 256))
                np.save(target / "pose36.npy", np.asarray([c.pose for c in commands], dtype=np.float32).reshape(-1, 36))
                (target / "latent_metadata.json").write_text(json.dumps(dict(variant="tram", lookahead_frames=0)))
            if metrics_path is not None:
                target = Path(metrics_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                metrics = dict(
                    variant="tram",
                    camera_extrinsics=self.extrinsics_mode,
                    auto_calibration=None if self.auto_calibration is None else self.auto_calibration.report(),
                    camera_pose_samples=list(camera_pose_samples),
                    source_size=size,
                    frames_read=frames,
                    stream_resets=losses,
                    capture_frames_dropped=source.dropped,
                    stale_input_or_output=stale,
                    socket_send_failures=failures,
                    latents_emitted=sent,
                    lookahead_frames=0,
                    source_window_frames=WINDOW,
                    model_load_s=self.load_s,
                    hmr_backend=self.hmr.backend,
                    detector_backend=self.detector.backend,
                    reference_protocol="RZ03" if emit_root else "RZ02",
                    output_rate_hz=None if sent < 2 else (sent - 1) / (last_send - first_send),
                    first_output_wait_s=None if first_send is None else first_send - first_input_at,
                )
                for stage, values in self.timing.items():
                    for percentile in (50, 95):
                        metrics[f"{stage}_p{percentile}_s"] = (
                            float(np.percentile(values, percentile)) if values else None
                        )
                target.write_text(json.dumps(metrics, indent=2) + "\n")
        return sent
