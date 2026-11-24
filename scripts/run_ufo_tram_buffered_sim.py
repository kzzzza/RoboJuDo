"""Visible M0/C_full4 sim experiment with the supplier's centered TRAM filters.

No real environment, DDS or robot transport is constructed. Space stops control;
Y returns to AMO, B resumes tracking, closing MuJoCo ends camera and recording.
"""

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def preview_main(output, frames, stop, model):
    """Separate Tk event loop: a stalled preview never blocks camera/inference."""
    import io
    import tkinter as tk

    from PIL import Image, ImageTk

    out = Path(output)
    window = tk.Tk()
    window.title(f"{model} | k4a LIVE camera (sim uses delayed reference)")
    width = min(840, window.winfo_screenwidth() // 2 - 30)
    height = width * 9 // 16
    window.geometry(f"{width}x{height + 100}+{window.winfo_screenwidth() // 2 + 10}+50")
    display = tk.Label(window, text="Stand upright, full body and feet visible", bg="#171717", fg="white")
    display.pack(fill="both", expand=True)
    status = tk.Label(window, text="Waiting for camera", anchor="w")
    status.pack(fill="x")
    start = tk.Button(
        window, text="Start camera / begin standing calibration", command=lambda: (out / "start-camera").touch()
    )
    start.pack(fill="x")
    latest = None
    last_report = 0.0

    def close():
        stop.set()
        window.destroy()

    def update():
        nonlocal latest, last_report
        if stop.is_set():
            window.destroy()
            return
        try:
            while True:
                latest = frames.get_nowait()
        except queue.Empty:
            pass
        now = time.monotonic()
        if latest is not None:
            jpeg, captured, index = latest
            picture = Image.open(io.BytesIO(jpeg))
            picture.thumbnail((width, height))
            photo = ImageTk.PhotoImage(picture)
            display.configure(image=photo, text="")
            display.image = photo
            state = {}
            try:
                state = json.loads((out / "status.json").read_text())
            except (OSError, ValueError):
                pass
            latency = state.get("capture_to_control_s", {}).get("p50")
            suffix = f" | sim delay {latency:.3f}s" if latency is not None else ""
            status.configure(
                text=f"LIVE frame {index}, age {1000 * (now - captured):.0f}ms | "
                f"{state.get('state', 'loading')}{suffix}"
            )
            if now - last_report >= 1:
                write_json(
                    out / "preview_status.json",
                    dict(frame=index, captured_at=captured, displayed_at=now, age_s=now - captured),
                )
                last_report = now
        if (out / "start-camera").exists():
            start.configure(state="disabled", text="Camera started; Space=stop, Y=AMO, B=tracking")
        window.after(40, update)

    window.protocol("WM_DELETE_WINDOW", close)
    write_json(out / "preview-ready.json", dict(ready=True))
    window.after(0, update)
    window.mainloop()


def vision_main(output, commands, stop, camera, preview_frames=None):
    # multiprocessing restores the parent's sys.path even with a different
    # executable. Restore this child's vision-only dependencies before imports.
    sys.path.insert(0, str(ROOT / ".venv-video/lib/python3.11/site-packages"))
    out = Path(output)
    log = (out / "vision.log").open("w", buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    source = None
    rows = []
    try:
        from robojudo.video.cpu_affinity import pin_cpu
        from robojudo.video.tram_buffered import BufferedTramWorker
        from robojudo.video.vision_source import LatestFrameSource, camera_frames

        pin_cpu("vision")
        worker = BufferedTramWorker(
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
        write_json(out / "vision-ready.json", dict(ready=True, waiting_for="start-camera"))
        while not (out / "start-camera").exists():
            if stop.wait(0.1):
                return

        def captured_frames():
            # Preview follows acquisition, including warmup/lost-person frames,
            # and does not inherit the centered model's playback delay.
            import cv2

            for frame in camera_frames(camera, backend="k4a"):
                if preview_frames is not None:
                    rgb = cv2.resize(frame.rgb, (640, 360))
                    ok, jpeg = cv2.imencode(
                        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
                    )
                    if ok:
                        try:
                            preview_frames.put_nowait((jpeg.tobytes(), frame.captured_at, frame.index))
                        except queue.Full:
                            pass  # Preview backpressure must not delay the control reference.
                yield frame

        source = LatestFrameSource(captured_frames())
        session = 1
        previous = None
        last_report = 0.0
        count = 0
        with (out / "reference.jsonl").open("w", buffering=1) as record:
            for frame in source:
                if stop.is_set():
                    break
                # Use absolute host capture time for interpolation and measured latency.
                frame = replace(frame, source_time=frame.captured_at, rgb=worker.calibration.rectify(frame.rgb))
                if previous is not None and not 0 < frame.captured_at - previous <= 2.0:
                    worker.reset()
                    session += 1
                    commands.put(dict(lost=True, session=session))
                previous = frame.captured_at
                try:
                    worker.push(frame)
                except worker.track_unavailable:
                    worker.reset()
                    session += 1
                    commands.put(dict(lost=True, session=session))
                    previous = None
                    continue
                now = time.monotonic()
                for result in worker.pending:
                    item = dict(
                        lost=False,
                        session=session,
                        frame=result.frame,
                        capture_time=result.timestamp_s,
                        produced_time=now,
                        newest_capture_time=frame.captured_at,
                        pose=result.pose,
                        z=result.z,
                    )
                    commands.put(item, timeout=2)
                    record.write(
                        json.dumps({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in item.items()}) + "\n"
                    )
                    rows.append(now - result.timestamp_s)
                    count += 1
                worker.pending.clear()
                if now - last_report > 1:
                    write_json(
                        out / "vision_status.json",
                        dict(
                            predictions=count,
                            session=session,
                            source_frame=frame.index,
                            calibration=worker.auto_calibration.report(),
                            capture_to_reference_s=percentiles(rows),
                            latest_inference_age_s=now - frame.captured_at,
                            centered_root_frames=21,
                            centered_joint_frames=17,
                            ik_average_frames=5,
                            stage_fps=30,
                            b_fps=50,
                            future_z_frames=8,
                        ),
                    )
                    # No OpenCV window: last diagnostic preview stalled inside GUI/video output.
                    import cv2

                    cv2.imwrite(str(out / "camera-latest.jpg"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                    last_report = now
    except BaseException:
        traceback.print_exc()
        write_json(out / "vision_error.json", dict(error=traceback.format_exc()))
        stop.set()
    finally:
        if source is not None:
            source.close()
        write_json(out / "vision_summary.json", dict(capture_to_reference_s=percentiles(rows)))


def percentiles(values):
    if not values:
        return dict(n=0)
    return dict(
        n=len(values),
        p50=float(np.percentile(values, 50)),
        p95=float(np.percentile(values, 95)),
        max=float(np.max(values)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", choices=["m0", "c-full4"], default="m0")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--show-camera", action="store_true", help="Open an independent live RGB window")
    parser.add_argument(
        "--wait-for-start", action="store_true", help="Wait for OUTPUT/start-camera before opening the camera"
    )
    parser.add_argument(
        "--playout-delay",
        type=float,
        default=1.2,
        help="Source-time playback delay in seconds, including lookahead and jitter buffer",
    )
    parser.add_argument("--seconds", type=float, default=900)
    args = parser.parse_args()
    if not 0.8 <= args.playout_delay <= 3 or not 0 < args.seconds <= 3600:
        parser.error("Expected playback delay 0.8..3s and duration 0..3600s")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "control.jsonl").exists():
        parser.error("Use a fresh output directory")
    if not args.wait_for_start:
        (out / "start-camera").touch()
    for key, value in dict(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        XDG_CACHE_HOME=str(ROOT / ".local/cache"),
        TORCH_HOME=str(ROOT / ".local/cache/torch"),
        YOLO_CONFIG_DIR=str(ROOT / ".local/video_runtime"),
        MPLCONFIGDIR=str(ROOT / ".local/video_runtime"),
        YOLO_AUTOINSTALL="false",
    ).items():
        os.environ[key] = value
    import torch

    torch.set_num_threads(1)
    from box import Box

    import robojudo.pipeline.ufo_amo_pipeline as base
    from robojudo.config.config_manager import ConfigManager
    from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg
    from robojudo.pipeline import pipeline_registry

    context = mp.get_context("spawn")
    # TRAM's pinned SMPL/Chumpy stack belongs to the existing vision environment.
    mp.set_executable(str(ROOT / ".venv-video/bin/python"))
    messages, stop = context.Queue(maxsize=500), context.Event()
    preview_frames = context.Queue(maxsize=2) if args.show_camera else None
    preview = (
        context.Process(target=preview_main, args=(str(out), preview_frames, stop, args.model))
        if args.show_camera
        else None
    )
    process = context.Process(target=vision_main, args=(str(out), messages, stop, args.camera, preview_frames))
    cfg = ConfigManager("g1_ufo_video_camera" + ("_amo" if args.model == "m0" else "_c_full4")).get_cfg()
    if not cfg.env.is_sim or cfg.env.env_type not in ("MujocoEnv", "SensorMujocoEnv"):
        raise RuntimeError("Buffered experiment supports MuJoCo only")
    cfg.ctrl = [KeyboardCtrlCfg(triggers={})]
    if args.model == "c-full4":
        cfg.visual_timeout_s = 5.0  # Only this in-memory experimental sim config.
    original_manager = base.CtrlManager

    class Manager(original_manager):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.pending = deque()
            self.latest = None
            self.session = None
            self.last_receive = 0.0
            self.auto_button = None
            self.used = None
            self.controllers["LatentCtrl"] = Box(
                inst=SimpleNamespace(
                    set_playing=lambda _: None,
                    cfg_ctrl=SimpleNamespace(source="buffered_sim"),
                    ended=False,
                    shutdown=lambda: None,
                    post_step_callback=lambda _: None,
                    get_data=self.reference,
                    process_triggers=lambda data: (data, []),
                )
            )

        def reference(self):
            now = time.monotonic()
            while True:
                try:
                    item = messages.get_nowait()
                except queue.Empty:
                    break
                self.last_receive = now
                if item["session"] != self.session or item["lost"]:
                    self.pending.clear()
                    self.latest = None
                    self.session = item["session"]
                if not item["lost"]:
                    self.pending.append(item)
            while self.pending and self.pending[0]["capture_time"] + args.playout_delay <= now:
                self.latest = self.pending.popleft()
            item = self.latest
            self.used = item
            if item is None:
                return dict(valid=False, person_lost=True, ended=False)
            age = now - item["capture_time"]
            return dict(
                valid=(age <= 5 and now - self.last_receive < 2.0),
                person_lost=False,
                ended=False,
                age=age,
                z=item["z"],
                frame_id=item["frame"],
                source_frame_id=item["frame"],
                session_id=item["session"],
                sample_time=item["capture_time"],
                capture_time=item["capture_time"],
                produced_time=item["produced_time"],
                root_position=item["pose"][:3],
                root_quaternion=item["pose"][[6, 3, 4, 5]],
            )

        def get_ctrl_data(self, env_data):
            data = super().get_ctrl_data(env_data)
            if self.auto_button is not None:
                for pressed in (True, False):
                    data.KeyboardCtrl.keyboard_event.append(dict(name=self.auto_button, pressed=pressed))
                self.auto_button = None
            return data

    pipeline = None
    capture_ages, output_ages, unique_ages = [], [], []
    last_id = None
    previous_target = None
    target_steps = []
    failure = None
    try:
        process.start()
        if preview is not None:
            preview.start()
        # AHRS subprocesses must use the control environment, not the vision one.
        mp.set_executable(sys.executable)
        with patch.object(base, "CtrlManager", Manager):
            pipeline = pipeline_registry.get(cfg.pipeline_type)(cfg)
        manager = pipeline.ctrl_manager
        viewer = pipeline.env.viewer
        if args.show_camera:
            import glfw

            x, y, width, height = glfw.get_monitor_workarea(glfw.get_primary_monitor())
            glfw.set_window_size(viewer.window, min(900, width // 2 - 30), min(800, height - 100))
            glfw.set_window_pos(viewer.window, x + 10, y + 50)
        auto_stage = 0
        amo_since = None
        began, last_report = time.monotonic(), 0.0
        with (out / "control.jsonl").open("w", buffering=1) as record:
            while time.monotonic() - began < args.seconds and viewer.is_alive and not stop.is_set():
                tick = time.monotonic()
                if (out / "stop").exists():
                    break
                if preview is not None and not preview.is_alive():
                    raise RuntimeError("Camera preview closed unexpectedly")
                if auto_stage == 0 and manager.latest is not None:
                    manager.auto_button, auto_stage = "a", 1
                elif auto_stage == 1 and pipeline.real_state == "PREPARED":
                    manager.auto_button, auto_stage = "y", 2
                elif auto_stage == 2 and pipeline.real_state == "AMO":
                    amo_since = amo_since or tick
                    if tick - amo_since > 1.5:
                        manager.auto_button, auto_stage = "b", 3
                # Any user keyboard input cancels automatic arming for this run.
                keyboard = manager.controllers["KeyboardCtrl"].inst
                if not keyboard.event_queue.empty():
                    auto_stage = 3
                    manager.auto_button = None
                pipeline.step()
                used_at = time.monotonic()
                item = manager.used
                if item is not None and pipeline.real_state == "TRACKING":
                    age = used_at - item["capture_time"]
                    after_output = used_at - item["produced_time"]
                    capture_ages.append(age)
                    output_ages.append(after_output)
                    identity = (item["session"], item["frame"])
                    if identity != last_id:
                        unique_ages.append(age)
                        last_id = identity
                    if previous_target is not None:
                        target_steps.append(float(np.mean((pipeline._last_q - previous_target) ** 2)))
                    previous_target = pipeline._last_q.copy()
                    record.write(
                        json.dumps(
                            dict(
                                at=used_at,
                                state=pipeline.real_state,
                                session=item["session"],
                                frame=item["frame"],
                                capture_to_control_s=age,
                                output_to_control_s=after_output,
                                q=pipeline.env.dof_pos.tolist(),
                                target=pipeline._last_q.tolist(),
                            )
                        )
                        + "\n"
                    )
                else:
                    previous_target = None
                if used_at - last_report > 1:
                    import glfw

                    title = f"TRAM centered filters | {args.model} | {pipeline.real_state}"
                    if capture_ages:
                        title += f" | capture -> sim {1000 * capture_ages[-1]:.0f} ms"
                    glfw.set_window_title(viewer.window, title)
                    write_json(
                        out / "status.json",
                        dict(
                            state=pipeline.real_state,
                            model=args.model,
                            robot_connected=False,
                            capture_to_control_s=percentiles(capture_ages),
                            new_reference_to_control_s=percentiles(unique_ages),
                            output_to_control_s=percentiles(output_ages),
                            target_step_rms_rad=float(np.sqrt(np.mean(target_steps))) if target_steps else None,
                            playback_delay_s=args.playout_delay,
                            queue=len(manager.pending),
                            failure=pipeline.stop_reason,
                            fault=pipeline._fault_stop,
                        ),
                    )
                    last_report = used_at
                if pipeline._fault_stop:
                    failure = pipeline.stop_reason
                    break
                time.sleep(max(0, 0.02 - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    except BaseException:
        failure = traceback.format_exc()
        raise
    finally:
        stop.set()
        if (out / "vision_error.json").exists() and failure is None:
            failure = json.loads((out / "vision_error.json").read_text())["error"]
        if pipeline is not None:
            pipeline.safe_stop()
            write_json(out / "control_metrics.json", pipeline.metrics())
            pipeline.ctrl_manager.shutdown()
            pipeline.env.shutdown()
        if process.pid is not None:
            process.join(8)
            if process.is_alive():
                process.terminate()
                process.join(3)
        if preview is not None and preview.pid is not None:
            preview.join(3)
            if preview.is_alive():
                preview.terminate()
                preview.join(2)
        write_json(
            out / "summary.json",
            dict(
                robot_connected=False,
                failure=failure,
                capture_to_control_s=percentiles(capture_ages),
                output_to_control_s=percentiles(output_ages),
                new_reference_to_control_s=percentiles(unique_ages),
                note=(
                    "Source timestamps retained. Control time measured after sim step/render; "
                    "not screen photon latency."
                ),
            ),
        )


if __name__ == "__main__":
    main()
