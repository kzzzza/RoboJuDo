"""Run RGB-BFM inference and feed LatentCtrl locally or over an SSH tunnel."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="MP4 replayed using presentation timestamps and sampled to 30 Hz")
    source.add_argument("--camera", type=int, help="Camera index")
    parser.add_argument("--camera-backend", choices=("opencv", "k4a"), default="opencv")
    parser.add_argument("--camera-rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Rotate raw camera input clockwise before detection")
    parser.add_argument("--show-camera", action="store_true", help="Open an RGB preview; q/Esc closes it")
    parser.add_argument("--show-detection-box", action="store_true",
                        help="Draw the selected person detector box in the RGB preview")
    parser.add_argument("--variant", choices=("original", "tcn", "mlp", "tcn-gru"), required=True)
    parser.add_argument("--emit-root", action="store_true", help="Send atomic RZ03 z/root references (local socket only)")
    parser.add_argument("--packages", default=".local/rgb_bfm")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vision-profile", choices=("auto", "legacy", "low-latency"), default="auto",
                        help="auto: low-latency for CUDA tcn/mlp cameras; legacy for files/Original/CPU")
    parser.add_argument("--hmr-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--detector-backend", choices=("auto", "torch", "tensorrt"), default="auto")
    parser.add_argument("--accel-dir", default=".local/vision_accel")
    parser.add_argument("--check-runtime", action="store_true",
                        help="Load/check the selected models and backend, then exit without camera/socket access")
    parser.add_argument("--ready-file", help="Signal model warmup completion before waiting for the local control socket")
    parser.add_argument("--socket", default="/tmp/robojudo_ufo_latent.sock")
    parser.add_argument("--ssh-target", help="Jetson SSH destination, e.g. user@robot; forward z over SSH")
    parser.add_argument("--tcp-port", type=int, default=5541, help="Loopback port on both SSH endpoints")
    parser.add_argument("--metrics-json")
    parser.add_argument("--output-dir", help="Save emitted streaming z and frame indices for comparison")
    args = parser.parse_args()
    if args.show_detection_box and (args.camera is None or not args.show_camera):
        parser.error("--show-detection-box requires --camera and --show-camera")
    if args.emit_root and (args.variant != "tcn-gru" or args.ssh_target):
        parser.error("--emit-root requires tcn-gru and a local socket")
    if args.ssh_target and args.ssh_target.startswith("-"):
        parser.error("--ssh-target must be a host or user@host")
    if not 1 <= args.tcp_port <= 65535:
        parser.error("--tcp-port must be between 1 and 65535")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    # FFmpeg callbacks into Python can deadlock native camera/decoder threads.
    # Keep FFmpeg's native stderr logger in this mixed OpenCV/PyAV process.
    os.environ.setdefault("PYAV_LOGGING", "off")
    runtime = Path(".local/video_runtime").resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime))
    os.environ.setdefault("MPLCONFIGDIR", str(runtime))
    for variable, relative in (("XDG_CACHE_HOME", ".local/cache"), ("TORCH_HOME", ".local/cache/torch"),
                               ("HF_HOME", ".local/cache/huggingface"), ("CUDA_CACHE_PATH", ".local/cache/cuda"),
                               ("TMPDIR", ".local/setup")):
        directory = Path(relative).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(variable, str(directory))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo/video"))
    if args.emit_root:
        os.environ["OPENBLAS_NUM_THREADS"]="1"
        from cpu_affinity import pin_cpu
        pin_cpu("vision")
    from vision_worker import VisionWorker

    tunnel = None
    preview = None
    try:
        if args.show_camera:
            from vision_source import CameraPreview

            # timm/torchvision can import PyAV, whose bundled FFmpeg conflicts
            # with Qt's first window initialization on some Linux desktops.
            # Create HighGUI before loading those model dependencies.
            preview = CameraPreview(show_detection_box=args.show_detection_box)
        if args.ssh_target:
            tunnel = subprocess.Popen([
                "ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
                "-L", f"127.0.0.1:{args.tcp_port}:127.0.0.1:{args.tcp_port}",
                args.ssh_target,
            ])
            time.sleep(0.5)
            if tunnel.poll() is not None:
                raise RuntimeError(f"SSH tunnel exited with status {tunnel.returncode}")

        def check_tunnel():
            if tunnel is not None and tunnel.poll() is not None:
                raise RuntimeError(f"SSH tunnel exited with status {tunnel.returncode}")

        fast = args.vision_profile == "low-latency" or (
            args.vision_profile == "auto" and args.camera is not None
            and args.variant in ("tcn", "mlp", "tcn-gru") and args.device.startswith("cuda"))
        if fast:
            from vision_fast import FastVisionWorker

            worker = FastVisionWorker(Path(args.packages), args.variant, args.device,
                                      cache_dir=args.accel_dir, hmr_backend=args.hmr_backend,
                                      detector_backend=args.detector_backend)
        else:
            worker = VisionWorker(Path(args.packages), args.variant, args.device)
        if args.check_runtime:
            print(f"Vision runtime ready: {args.variant}, {args.vision_profile}", flush=True)
            return
        if args.ready_file:
            ready=Path(args.ready_file)
            ready.parent.mkdir(parents=True,exist_ok=True)
            temporary=ready.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(variant=args.variant,ready_at=time.monotonic())))
            temporary.replace(ready)
        count = worker.run(video=args.video, camera=args.camera, socket_path=args.socket,
                           metrics_path=args.metrics_json, output_dir=args.output_dir,
                           camera_backend=args.camera_backend, show_camera=args.show_camera,
                           camera_rotation=args.camera_rotate, emit_root=args.emit_root,
                           show_detection_box=args.show_detection_box,
                           preview=preview,
                           tcp_host="127.0.0.1" if tunnel is not None else None,
                           tcp_port=args.tcp_port, healthcheck=check_tunnel if tunnel is not None else None)
    finally:
        if preview is not None:
            preview.close()
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=3)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
    print(f"Sent {count} {args.variant} latents")


if __name__ == "__main__":
    main()
