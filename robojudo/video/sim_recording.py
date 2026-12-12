"""Nonblocking RGB/state transport and independent stacked-video sim recording.

The control process never renders or encodes recording frames. A separate EGL
process renders snapshots into its own MjData, then encodes RGB above simulation
on a common wall-clock timeline. This preserves visible control latency.
"""

import argparse
import io
import json
import os
import queue
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOCKET_ENV = "ROBOJUDO_SIM_RECORD_SOCKET"
WIDTH, HEIGHT, FPS = 960, 540, 25
STAMP = struct.Struct("<d")


def _json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def create_directory(model, variant, root=None, now=None):
    model_name = {"m0": "m0", "v8": "v8", "c-full4": "c_full"}[model]
    if variant not in {"tcn", "tcn-gru", "teacher"}:
        raise ValueError("Unknown recording vision model")
    folder = Path(root or ROOT / "output/record") / f"{model_name}_{variant.replace('-', '_')}"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(ZoneInfo("Asia/Shanghai"))).strftime("%Y_%m%d_%H%M")
    for index in range(10000):
        target = folder / (stamp if not index else f"{stamp}_{index:02d}")
        try:
            target.mkdir()
            return target
        except FileExistsError:
            continue
    raise FileExistsError("Too many recordings in the same minute")


class RecordingSession:
    """Owned by a sim launcher, never by a real-robot runner."""

    def __init__(self, model, variant, *, python=None, root=None):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("--record requires ffmpeg")
        self.directory = create_directory(model, variant, root)
        self.socket_path = f"/tmp/rjd-record-{uuid.uuid4().hex}.sock"
        self.environment = {SOCKET_ENV: self.socket_path}
        self.closed = False
        _json(
            self.directory / "recording.json",
            dict(
                status="starting",
                model=model,
                vision=variant,
                video="record.mp4",
                width=WIDTH,
                height=2 * HEIGHT,
                fps=FPS,
                layout="RGB top / actual simulated robot bottom",
                timezone="Asia/Shanghai",
                synchronization="wall clock; RGB is not shifted to hide control latency",
            ),
        )
        environment = os.environ.copy()
        environment.update(
            MUJOCO_GL="egl", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
        )
        environment.pop(SOCKET_ENV, None)
        self.log = (self.directory / "recorder.log").open("w")
        try:
            self.process = subprocess.Popen(
                [
                    str(python or sys.executable),
                    "-m",
                    "robojudo.video.sim_recording",
                    "--serve",
                    str(self.directory),
                    "--socket",
                    self.socket_path,
                ],
                cwd=ROOT,
                env=environment,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 15
            while not (self.directory / "ready.json").exists():
                self.check()
                if time.monotonic() > deadline:
                    raise TimeoutError("Video recorder did not start")
                time.sleep(0.05)
        except BaseException:
            self.close()
            raise
        print(f"Recording RGB + simulation: {self.directory / 'record.mp4'}", flush=True)

    def check(self):
        if self.process.poll() is not None:
            detail = (self.directory / "recorder.log").read_text(errors="replace")[-2000:]
            raise RuntimeError(f"Video recorder exited unexpectedly: {detail}")

    def close(self):
        if self.closed:
            return
        self.closed = True
        (self.directory / "stop").touch()
        process = getattr(self, "process", None)
        if process is not None:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.returncode:
                print(f"Recording failed; see {self.directory / 'recorder.log'}", file=sys.stderr, flush=True)
        self.log.close()
        Path(self.socket_path).unlink(missing_ok=True)


class _Sender:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.sent = self.dropped = 0
        self.next_frame_at = 0.0

    def due(self, timestamp):
        if timestamp < self.next_frame_at:
            return False
        self.next_frame_at += (int((timestamp - self.next_frame_at) * FPS) + 1) / FPS
        return True

    def send(self, kind, timestamp, payload):
        try:
            self.socket.sendto(kind + STAMP.pack(timestamp) + payload, self.endpoint)
            self.sent += 1
        except (BlockingIOError, FileNotFoundError, ConnectionRefusedError, OSError):
            self.dropped += 1

    def close(self):
        self.socket.close()


class CameraPublisher(_Sender):
    """Single pending image; JPEG work stays outside the acquisition thread."""

    def __init__(self, endpoint):
        super().__init__(endpoint)
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._encode, name="RecordRGB", daemon=True)
        self.thread.start()

    @classmethod
    def from_environment(cls):
        endpoint = os.environ.get(SOCKET_ENV)
        return cls(endpoint) if endpoint else None

    def offer(self, rgb, captured_at):
        if not self.due(captured_at):
            return
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self.frames.put_nowait((np.array(rgb, copy=True), captured_at))
        except queue.Full:
            self.dropped += 1

    def _encode(self):
        from PIL import Image

        while not self.stop.is_set():
            try:
                rgb, captured_at = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                image = Image.fromarray(rgb)
                image.thumbnail((WIDTH, HEIGHT))
                for quality in (80, 60, 40, 20):
                    output = io.BytesIO()
                    image.save(output, format="JPEG", quality=quality)
                    payload = output.getvalue()
                    if len(payload) <= 180_000:
                        self.send(b"R", captured_at, payload)
                        break
                else:
                    self.dropped += 1
            except Exception:
                self.dropped += 1

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        super().close()


class SimulationPublisher(_Sender):
    def __init__(self, endpoint, env):
        if not env.cfg_env.is_sim:
            raise ValueError("RGB/sim recording is only available for simulation")
        super().__init__(endpoint)
        import mujoco

        self.mujoco, self.env = mujoco, env
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(env.model, self.spec), dtype=np.float64)

    @classmethod
    def from_environment(cls, env):
        endpoint = os.environ.get(SOCKET_ENV)
        return cls(endpoint, env) if endpoint else None

    def publish(self, mode=""):
        now = time.monotonic()
        if not self.due(now):
            return
        # Never hold the physical sensor lock during IPC, rendering or encoding.
        with getattr(self.env, "_physics_lock", nullcontext()):
            self.mujoco.mj_getState(self.env.model, self.env.data, self.state, self.spec)
        camera = getattr(getattr(self.env, "viewer", None), "cam", None)
        view = (
            None
            if camera is None
            else dict(
                lookat=np.asarray(camera.lookat).tolist(),
                distance=float(camera.distance),
                elevation=float(camera.elevation),
                azimuth=float(camera.azimuth),
                type=int(camera.type),
                fixedcamid=int(camera.fixedcamid),
                trackbodyid=int(camera.trackbodyid),
            )
        )
        message = dict(
            xml=str(Path(self.env.cfg_env.xml).resolve()),
            scene_style=self.env.cfg_env.scene_style,
            state=self.state.tolist(),
            camera=view,
            mode=mode,
        )
        self.send(b"S", now, json.dumps(message, separators=(",", ":")).encode())


def compose(rgb, simulation, elapsed, rgb_age, sim_age, label):
    from PIL import Image, ImageDraw, ImageOps

    canvas = Image.new("RGB", (WIDTH, HEIGHT * 2), "black")
    for offset, frame in ((0, rgb), (HEIGHT, simulation)):
        image = ImageOps.contain(Image.fromarray(frame), (WIDTH, HEIGHT))
        canvas.paste(image, ((WIDTH - image.width) // 2, offset + (HEIGHT - image.height) // 2))
    draw = ImageDraw.Draw(canvas)
    for y, text in (
        (0, f"RGB live | t={elapsed:.2f}s | age={rgb_age * 1000:.0f}ms"),
        (HEIGHT, f"SIM {label} | t={elapsed:.2f}s | state age={sim_age * 1000:.0f}ms"),
    ):
        draw.rectangle((0, y, WIDTH, y + 24), fill="black")
        draw.text((8, y + 5), text, fill="white")
    return np.asarray(canvas)


def serve(directory, endpoint):
    import mujoco
    from PIL import Image

    from robojudo.environment.utils.mujoco_render import load_model

    directory = Path(directory)
    report = json.loads((directory / "recording.json").read_text())
    receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    receiver.bind(endpoint)
    receiver.setblocking(False)
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    renderer = encoder = stderr = None
    latest_rgb = latest_state = model = data = None
    rgb_time = sim_time = 0.0
    camera = mujoco.MjvCamera()
    frames = received_rgb = received_states = repeated = 0
    previous_pair = None
    start = due = None
    failure = None
    _json(directory / "ready.json", dict(ready=True))
    try:
        with (directory / "frames.jsonl").open("w", buffering=1) as timestamps:
            while not stopping and not (directory / "stop").exists():
                for _ in range(128):
                    try:
                        packet = receiver.recv(256_000)
                    except BlockingIOError:
                        break
                    if len(packet) < 9:
                        continue
                    stamp = STAMP.unpack_from(packet, 1)[0]
                    if packet[:1] == b"R":
                        latest_rgb = packet[9:]
                        rgb_time = stamp
                        received_rgb += 1
                    elif packet[:1] == b"S":
                        latest_state = json.loads(packet[9:])
                        sim_time = stamp
                        received_states += 1
                if latest_rgb is None or latest_state is None:
                    time.sleep(0.01)
                    continue
                if renderer is None:
                    model = load_model(latest_state["xml"], latest_state["scene_style"])
                    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
                    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
                    data = mujoco.MjData(model)
                    renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
                    # Warm EGL shaders before starting the output clock. The
                    # next receive pass refreshes snapshots accumulated here.
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data)
                    renderer.render()
                    stderr = (directory / "ffmpeg.log").open("w")
                    encoder = subprocess.Popen(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-n",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-s",
                            f"{WIDTH}x{HEIGHT * 2}",
                            "-r",
                            str(FPS),
                            "-i",
                            "pipe:0",
                            "-an",
                            "-c:v",
                            "libx264",
                            "-threads",
                            "2",
                            "-preset",
                            "ultrafast",
                            "-crf",
                            "23",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(directory / "record.mp4"),
                        ],
                        stdin=subprocess.PIPE,
                        stderr=stderr,
                        start_new_session=True,
                    )
                    start = due = time.monotonic()
                    report.update(status="recording", started_monotonic=start)
                    _json(directory / "recording.json", report)
                    continue
                now = time.monotonic()
                if now < due:
                    time.sleep(min(0.005, due - now))
                    continue
                state = np.asarray(latest_state["state"], dtype=np.float64)
                mujoco.mj_setState(model, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
                mujoco.mj_forward(model, data)
                if latest_state["camera"] is not None:
                    for name, value in latest_state["camera"].items():
                        if name == "lookat":
                            camera.lookat[:] = value
                        else:
                            setattr(camera, name, value)
                else:
                    camera.lookat[:] = data.qpos[:3]
                    camera.distance, camera.elevation, camera.azimuth = 3.0, -10.0, 180.0
                renderer.update_scene(data, camera=camera)
                sim_rgb = renderer.render()
                rgb = np.asarray(Image.open(io.BytesIO(latest_rgb)).convert("RGB"))
                picture = compose(
                    rgb,
                    sim_rgb,
                    now - start,
                    now - rgb_time,
                    now - sim_time,
                    f"{report['model']} + {report['vision']} | {latest_state['mode']}",
                )
                # Keep video duration on the wall clock even if the encoder lags.
                # Missed recording ticks repeat this snapshot; no control backlog.
                count = max(1, int((now - due) * FPS) + 1)
                for _ in range(count):
                    encoder.stdin.write(picture.tobytes())
                    timestamps.write(
                        json.dumps(
                            dict(
                                frame=frames,
                                elapsed_s=frames / FPS,
                                sampled_at=now,
                                rgb_captured_at=rgb_time,
                                sim_sampled_at=sim_time,
                            )
                        )
                        + "\n"
                    )
                    frames += 1
                    repeated += int(previous_pair == (rgb_time, sim_time))
                    previous_pair = (rgb_time, sim_time)
                    due += 1 / FPS
    except BaseException as exc:
        failure = str(exc)
        raise
    finally:
        try:
            if encoder is not None:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    code = encoder.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    encoder.kill()
                    code = encoder.wait()
                if code:
                    failure = failure or f"ffmpeg exit {code}; see ffmpeg.log"
            if renderer is not None:
                renderer.close()
        finally:
            if stderr is not None:
                stderr.close()
            receiver.close()
            Path(endpoint).unlink(missing_ok=True)
            report.update(
                status="failed" if failure else "complete" if frames else "no_frames",
                error=failure,
                frames=frames,
                duration_s=frames / FPS,
                received_rgb=received_rgb,
                received_states=received_states,
                repeated_frames=repeated,
            )
            _json(directory / "recording.json", report)
    if failure:
        raise RuntimeError(failure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    serve(args.serve, args.socket)
