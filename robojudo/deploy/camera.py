"""Open Azure Kinect RGB and MuJoCo viewer for a UFO video-control demo."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from robojudo.deploy.options import (
    add_trial_arguments, add_vision_arguments, trial_commands, validate_trial_arguments,
)
from robojudo.video.latent_packet import VARIANTS
from robojudo.deploy.models import CONTROL_MODELS, add_unified_arguments, select_control, unified_flags


from robojudo.deploy.processes import stop_process


def _stop(process):
    stop_process(process, interrupt_timeout=10, terminate_timeout=5)


def _last_lines(path: Path) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-20:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default=None)
    parser.add_argument("--policy-version", choices=tuple(CONTROL_MODELS), default=None)
    parser.add_argument("--policy-path", help="C_full4 selected16000 checkpoint")
    parser.add_argument("--with-amo", action="store_true", help="Sim keys A/Y/B, space=R2; arrows=walk, J/L=turn")
    parser.add_argument("--camera", type=int, default=0, help="Azure Kinect device index")
    parser.add_argument("--camera-backend", choices=("k4a", "opencv"), default="k4a")
    parser.add_argument("--control-python", default=".venv/bin/python")
    parser.add_argument("--vision-python", default=".venv-video/bin/python")
    parser.add_argument("--output", default=".local/camera_demo")
    parser.add_argument("--max-steps", type=int, help="Optional finite MuJoCo run for diagnosis")
    parser.add_argument("--record", action="store_true", help="Save stacked RGB/simulation MP4 under output/record")
    parser.add_argument("--no-preview", action="store_true", help="Run without the camera window for diagnosis")
    parser.add_argument("--show-detection-box", action="store_true",
                        help="Draw the selected person detector box in Camera RGB")
    add_unified_arguments(parser, launcher=True)
    add_vision_arguments(parser)
    add_trial_arguments(parser, vision=True, control=True)
    args = parser.parse_args()
    model = select_control(args, parser)
    validate_trial_arguments(args, parser)
    vision_flags, control_flags = trial_commands(args)
    vextra, cextra = unified_flags(args, Path(__file__).resolve().parents[2], real=False)
    vision_flags += vextra
    control_flags += cextra
    advanced = model.requires_amo
    root = Path(__file__).resolve().parents[2]
    if args.show_detection_box and args.no_preview:
        parser.error("--show-detection-box requires the camera preview")

    if not args.no_preview and not os.environ.get("DISPLAY"):
        parser.error("Camera RGB and MuJoCo windows require a desktop DISPLAY")
    output = (root / args.output).resolve() / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    output.mkdir(parents=True)
    socket_path = Path(f"/tmp/robojudo_ufo_camera_{os.getpid()}.sock")
    control_log = output / "control.log"
    vision_log = output / "vision.log"
    control_metrics = output / "control_metrics.json"
    vision_metrics = output / "vision_metrics.json"
    config = "g1_ufo_video_camera" + ("_unified" if args.ufo_only else model.config_suffix or ("_amo" if args.with_amo else ""))
    control_cmd = [str(root / args.control_python), str(root / "scripts/run_pipeline.py"),
                   "-c", config,
                   "--latent-variant", args.variant,
                   "--latent-socket", str(socket_path), "--metrics-json", str(control_metrics)]
    control_cmd += control_flags
    if args.policy_path is not None:
        control_cmd += ["--policy-path", args.policy_path]
    if args.max_steps is not None:
        control_cmd += ["--max-steps", str(args.max_steps)]
    vision_cmd = [str(root / args.vision_python), str(root / "scripts/run_ufo_video_source.py"),
                  "--camera", str(args.camera), "--camera-backend", args.camera_backend,
                  "--camera-rotate", str(args.camera_rotate),
                  "--variant", args.variant, "--packages", str((root / args.packages).resolve()),
                  "--device", args.device, "--socket", str(socket_path),
                  "--vision-profile", args.vision_profile, "--hmr-backend", args.hmr_backend,
                  "--detector-backend", args.detector_backend,
                  "--accel-dir", str(root / args.accel_dir),
                  "--metrics-json", str(vision_metrics)]
    vision_cmd += vision_flags
    if advanced:
        vision_cmd.append("--emit-root")
        vision_cmd += ["--ready-file",str(output/"vision-ready.json")]
    if not args.no_preview:
        vision_cmd.append("--show-camera")
    if args.show_detection_box:
        vision_cmd.append("--show-detection-box")
    if args.display_ref:
        vision_cmd.append("--display_ref")

    control = vision = recording = None
    environment=os.environ.copy()
    if args.variant == 'teacher':
        from robojudo.video.visual_reset import ENV
        environment[ENV] = str(socket_path) + '.reset'
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    if advanced:
        environment.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    try:
        if args.record or args.display_ref:
            from robojudo.video.sim_recording import RecordingSession
            recording = RecordingSession(args.policy_version, args.variant, python=root / args.control_python,
                                         with_reference=args.display_ref, record=args.record, display=args.display_ref)
            environment.update(recording.environment)
        with control_log.open("w") as control_file, vision_log.open("w") as vision_file:
            if advanced:
                vision=subprocess.Popen(vision_cmd,cwd=root,env=environment,stdout=vision_file,
                    stderr=subprocess.STDOUT,start_new_session=True)
                until=time.monotonic()+60
                while not (output/"vision-ready.json").exists():
                    if vision.poll() is not None or time.monotonic()>until:
                        raise RuntimeError(f"Vision warmup failed:\n{_last_lines(vision_log)}")
                    time.sleep(.05)
            control = subprocess.Popen(control_cmd, cwd=root, env=environment, stdout=control_file,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 30
            while not socket_path.exists():
                if control.poll() is not None:
                    raise RuntimeError(f"MuJoCo exited ({control.returncode}):\n{_last_lines(control_log)}")
                if time.monotonic() > deadline:
                    raise TimeoutError("MuJoCo did not create the latent socket within 30 seconds")
                time.sleep(0.05)
            if vision is None:
                vision = subprocess.Popen(vision_cmd, cwd=root, env=environment, stdout=vision_file,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            print(f"Camera RGB + MuJoCo: {args.variant}; press q/Esc in Camera RGB or Ctrl+C to stop", flush=True)
            if args.ufo_only:
                print("UFO only. A pose -> Y calibrate and walk -> B video. Y/X walk, Space stop.", flush=True)
            elif args.with_amo:
                print(f"Control: {args.policy_version.upper()} + AMO; A: 3s pose -> Y: AMO -> B: "
                      + (f"calibrate then {args.policy_version.upper()}" if advanced else "UFO")
                      + "; Y/X: AMO; Space: stop", flush=True)
            else:
                print("Control: M0 only; press R to enable video tracking. "
                      "Use --with-amo for A -> Y -> B.", flush=True)
            print(f"Logs: {output}", flush=True)
            while True:
                if recording is not None:
                    recording.check()
                if vision.poll() is not None:
                    if vision.returncode:
                        raise RuntimeError(f"Vision exited ({vision.returncode}):\n{_last_lines(vision_log)}")
                    print("Camera preview closed", flush=True)
                    break
                if control.poll() is not None:
                    if control.returncode:
                        raise RuntimeError(f"MuJoCo exited ({control.returncode}):\n{_last_lines(control_log)}")
                    print("MuJoCo run completed", flush=True)
                    break
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopping camera demo", flush=True)
    finally:
        try:
            _stop(vision)
        finally:
            try:
                _stop(control)
            finally:
                if recording is not None:
                    recording.close()
        socket_path.unlink(missing_ok=True)
        if control_metrics.exists():
            metrics = json.loads(control_metrics.read_text())
            print(f"MuJoCo policy steps: {metrics['policy_steps']}; "
                  f"unique camera frames used: {metrics['unique_latent_frames']}", flush=True)


if __name__ == "__main__":
    main()
