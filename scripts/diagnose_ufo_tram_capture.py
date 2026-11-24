"""Record k4a/TRAM intermediate tensors and packets for offline/sim diagnosis; no robot I/O."""

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-file", required=True)
    parser.add_argument("--seconds", type=float, default=55)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "trace.npz").exists():
        raise ValueError("Use a fresh output directory")
    for key, path in [
        ("XDG_CACHE_HOME", ".local/cache"),
        ("TORCH_HOME", ".local/cache/torch"),
        ("YOLO_CONFIG_DIR", ".local/video_runtime"),
        ("MPLCONFIGDIR", ".local/video_runtime"),
    ]:
        os.environ.setdefault(key, str(ROOT / path))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["PYAV_LOGGING"] = "off"
    import cv2

    from robojudo.video import tram_worker as module
    from robojudo.video.cpu_affinity import pin_cpu
    from robojudo.video.latent_packet import decode_packet

    pin_cpu("vision")
    worker = module.TramVisionWorker(
        ROOT / ".local/ufo_tram",
        None,
        None,
        "cuda:0",
        cache_dir=ROOT / ".local/vision_accel",
        profile="auto",
        hmr_backend="auto",
        detector_backend="auto",
        extrinsics_mode="auto-fixed",
    )
    rows = []
    packets = []
    current = {}
    crops = []
    first_valid = None
    phase_old = None
    push = worker.push
    decode = worker._decode_latest
    world = worker.world_pose
    pose_push = worker.pose.push
    prep = worker.preprocess_rgb
    session = worker.encoder.encoder.encoder

    def prepare(rgb, box):
        batch = prep(rgb, box)
        # Individual model crops permit deterministic offline window replay.
        crops.append(np.asarray(batch["img"], dtype=np.float16).copy())
        current["crop_index"] = len(crops) - 1
        current["box"] = np.asarray(box).copy()
        return batch

    def world_pose(raw, r, t):
        value = world(raw, r, t)
        for key in ["dof", "root_pos", "root_rot_6d"]:
            current["raw_" + key] = np.asarray(raw[key]).copy()
        current["world_pose"] = value.copy()
        return value

    def decoded(features):
        value = decode(features)
        if value is not None:
            current["static_prob"] = np.asarray(value[1]).copy()
            current["human_soles"] = np.asarray(value[2]).copy()
        return value

    def pose(p, t, prob, soles):
        result = pose_push(p, t, prob, soles)
        current["corrected_pose"] = result.copy()
        current["ik_delta"] = worker.pose._delta.copy()
        current["root_correction"] = worker.pose._correction.copy()
        return result

    def infer(outputs, inputs):
        for key, value in inputs.items():
            current["B_" + key] = value[0].copy()
        return session.run(outputs, inputs)

    worker.preprocess_rgb = prepare
    worker.world_pose = world_pose
    worker._decode_latest = decoded
    worker.pose.push = pose
    worker.encoder.encoder.encoder = SimpleNamespace(run=infer)

    def observed(frame):
        current.clear()
        current.update(
            frame=frame.index, captured_at=frame.captured_at, source_time=frame.source_time, started_at=time.monotonic()
        )
        try:
            command = push(frame)
            if command is not None:
                current.update(z=command.z.copy(), yaw=command.yaw, timestamp=command.timestamp_s)
            return command
        finally:
            current["finished_at"] = time.monotonic()
            rows.append(dict(current))

    worker.push = observed

    @contextmanager
    def sender(*args, **kwargs):
        def send(data):
            nonlocal first_valid
            packet = decode_packet(data)
            now = time.monotonic()
            if not packet.person_lost and first_valid is None:
                first_valid = now
            packets.append(
                dict(
                    frame=packet.sequence,
                    session=int(packet.session_id),
                    sent_at=now,
                    lost=bool(packet.person_lost),
                    capture_time=packet.capture_time,
                )
            )

        yield send, None

    class Preview:
        def __init__(self):
            self.last_snapshot = 0

        def show(self, frame, box):
            nonlocal phase_old
            elapsed = 0 if first_valid is None else time.monotonic() - first_valid
            phase = (
                "CALIBRATE: stand upright"
                if first_valid is None
                else "SETTLE: stay still"
                if elapsed < 5
                else "STILL 1: do not move"
                if elapsed < 25
                else "SLOW: raise/lower one arm"
                if elapsed < 40
                else "STILL 2: do not move"
            )
            if phase != phase_old:
                print("PHASE", phase, "elapsed", round(elapsed, 2), flush=True)
                phase_old = phase
            if time.monotonic() - self.last_snapshot > 2:
                self.last_snapshot = time.monotonic()
                image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(image, f"{phase} {elapsed:.1f}s", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                cv2.imwrite(str(out / f"frame_{frame.index:06d}.jpg"), image)
                (out / "progress.json").write_text(json.dumps(dict(phase=phase, elapsed=elapsed, frame=frame.index)))
            return elapsed < args.seconds

        def close(self):
            pass

    preview = Preview()
    (out / "model_ready.json").write_text(json.dumps({"ready": True, "robot_connected": False}))
    print("MODEL READY; waiting for start file", flush=True)
    deadline = time.monotonic() + 600
    while not Path(args.start_file).exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Start signal not received")
        time.sleep(0.1)
    began = time.monotonic()

    def health():
        if time.monotonic() - began > 150:
            raise TimeoutError("Capture did not complete within 150 seconds")

    try:
        with patch.object(module, "wait_for_control", lambda *_: None), patch.object(module, "packet_sender", sender):
            worker.run(
                video=None,
                camera=args.camera,
                socket_path="unused-no-transport",
                metrics_path=out / "vision_metrics.json",
                output_dir=None,
                camera_backend="k4a",
                show_camera=False,
                camera_rotation=0,
                emit_root=True,
                preview=preview,
                healthcheck=health,
            )
    finally:
        preview.close()
        valid = [row for row in rows if "z" in row]
        if valid:
            common = set.intersection(*(set(row) for row in valid))
            arrays = {key: np.asarray([r[key] for r in valid]) for key in common if valid[0][key] is not None}
            np.savez_compressed(out / "trace.npz", **arrays)
        if crops:
            np.save(out / "crops-fp16.npy", np.stack(crops))
        (out / "packets.json").write_text(json.dumps(packets, indent=2))
        (out / "capture.json").write_text(
            json.dumps(
                dict(
                    first_valid=first_valid,
                    total_frames=len(rows),
                    predictions=len(valid),
                    robot_connected=False,
                    phase_seconds=[0, 5, 25, 40, args.seconds],
                    note="JPEG snapshots every 2 seconds; use trace timestamps for timing",
                ),
                indent=2,
            )
        )
        print("CAPTURE SAVED", out, "predictions", len(valid), flush=True)


if __name__ == "__main__":
    main()
