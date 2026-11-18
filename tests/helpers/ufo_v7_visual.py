"""Finite recorded OpenCV -> GPU RootHead -> CPU estimate/Actor -> MuJoCo test."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(camera=False):
    output = ROOT / (".local/ufo_v7/live-camera" if camera else ".local/ufo_v7/full-visual")
    output.mkdir(parents=True, exist_ok=True)
    path = str(output / "latent.sock")
    ready = output / "vision-ready.json"
    ready.unlink(missing_ok=True)
    environment = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYAV_LOGGING": "off",
    }
    environment.pop("UFO_REAL_ROBOT_OK", None)
    processes = []
    try:
        with (output / "control.log").open("w") as c, (output / "vision.log").open("w") as v:
            source = (
                ["--camera", "0", "--camera-backend", "opencv", "--camera-rotate", "270", "--show-camera"]
                if camera
                else ["--video", str(ROOT / ".local/vision_benchmark/upright/opencv_rotated.mp4")]
            )
            vision = subprocess.Popen(
                [
                    str(ROOT / ".venv-video/bin/python"),
                    str(ROOT / "scripts/run_ufo_video_source.py"),
                    *source,
                    "--variant",
                    "tcn-gru",
                    "--ready-file",
                    str(ready),
                    "--vision-profile",
                    "low-latency",
                    "--emit-root",
                    "--socket",
                    path,
                    "--metrics-json",
                    str(output / "vision.json"),
                ],
                cwd=ROOT,
                env=environment,
                stdout=v,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(vision)
            until = time.monotonic() + 60
            while not ready.exists():
                if vision.poll() is not None or time.monotonic() > until:
                    raise RuntimeError("Visual model warmup failed")
                time.sleep(0.05)
            control = subprocess.Popen(
                [
                    str(ROOT / ".venv/bin/python"),
                    str(ROOT / "tests/helpers/ufo_v7_sim.py"),
                    str(output / "control.json"),
                    "--socket",
                    path,
                    *(["--live"] if camera else []),
                ],
                cwd=ROOT,
                env=environment,
                stdout=c,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(control)
            control.wait(timeout=100)
            if control.returncode:
                raise RuntimeError(f"Control failed: {control.returncode}")
            if camera:
                os.killpg(vision.pid, signal.SIGINT)
            vision.wait(timeout=10)
            if vision.returncode:
                raise RuntimeError(f"Vision failed: {vision.returncode}")
            print(
                json.dumps(
                    dict(
                        passed=True,
                        robot_connected=False,
                        source="live OpenCV" if camera else "previous OpenCV capture",
                        output=str(output),
                    )
                )
            )
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
        Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true")
    run(parser.parse_args().camera)
