"""Read-only Decoder pose display, isolated from inference and robot control."""

import argparse
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

import numpy as np

from .sim_recording import ROOT, SOCKET_ENV, REFERENCE_ENV as RECORD_REFERENCE_ENV, _Sender, _json

WINDOW = ("Teacher Decoder reference - XY readout" if os.environ.get("RGB_BFM_XY_CONFIG")
          else "Teacher Decoder reference - raw pose")


class ReferencePublisher:
    """Small nonblocking pose packets; never render or step physics in vision."""

    def __init__(self, endpoint, adapter, recording_endpoint=None):
        self.senders = [_Sender(p) for p in (endpoint, recording_endpoint) if p]
        self.xml = str(adapter.source_xml)
        # Decoder output is NMR order, NOT MuJoCo qpos/XML order.
        self.joint_names = list(adapter.model_joint_names)
        self.last_pose = None

    def publish(self, sample, state, session_id, *, eof=False, reset_id=None, reset_at=None):
        if state is not None:
            self.last_pose = dict(xml=self.xml, joint_names=self.joint_names,
                                  root_position=np.asarray(state["root_position"]).tolist(),
                                  root_quaternion=np.asarray(state["root_quaternion"]).tolist(),
                                  dof=np.asarray(state["dof"]).tolist(),
                                  source_frame_id=sample.source_frame_id, captured_at=sample.captured_at)
            if "xy_readout" in state:
                self.last_pose.update(xy_readout=state["xy_readout"], xy_disabled=state["xy_disabled"],
                                      xy_bad_frames=state["xy_bad_frames"])
        status = "ended" if eof else "lost" if state is None else "held" if sample.held else "fresh"
        message = dict(self.last_pose or {}, version=1, status=status, frame_id=sample.index,
                       session_id=session_id, sample_time=sample.sample_time, produced_at=time.monotonic(),
                       reset_id=reset_id, reset_at=reset_at)
        payload = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
        for sender in self.senders:
            sender.send(b"D", message["produced_at"], payload)

    def close(self):
        for sender in self.senders:
            sender.close()


class ReferenceScene:
    """Use the Decoder's own XML and joint names; mj_forward only, no dynamics."""

    def __init__(self, xml, joint_names, width=960, height=540, *, grid=True):
        import mujoco
        self.mj = mujoco
        self.xml, self.joint_names = str(xml), list(joint_names)
        spec = mujoco.MjSpec.from_file(self.xml)
        if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
            spec.worldbody.add_geom(name="decoder_display_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                    size=[20, 20, .1], rgba=[.85, .87, .9, .45], contype=0, conaffinity=0)
        for i in range(-10, 11) if grid else ():
            for axis in range(2):
                pos, size = [0., 0., .002], [5., 5., .001]
                pos[axis], size[axis] = i * .5, .002
                color = [.55, .58, .62, 1] if i else ([.2, .65, .25, 1] if axis == 0 else [.8, .25, .2, 1])
                spec.worldbody.add_geom(name=f"decoder_grid_{axis}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=pos, size=size, rgba=color, contype=0, conaffinity=0)
        spec.worldbody.add_light(name="decoder_display_light", pos=[0, 0, 3], dir=[0, 0, -1],
                                type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        free = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1 or len(set(joint_names)) != len(joint_names):
            raise ValueError("Decoder display needs one free root and unique joint names")
        self.root_address = int(self.model.jnt_qposadr[free[0]])
        self.addresses = []
        for name in joint_names:
            joint = self.model.joint(name)
            if self.model.jnt_type[joint.id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Decoder reference joint is not a hinge: {name}")
            self.addresses.append(int(joint.qposadr[0]))
        self.width, self.height = width, height
        self.model.vis.global_.offwidth = max(width, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height, self.model.vis.global_.offheight)
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 2.8, -12., 180.
        self.message = None

    def apply(self, message):
        if str(message["xml"]) != self.xml or list(message["joint_names"]) != self.joint_names:
            raise ValueError("Decoder reference model/joint layout changed")
        p, q, d = (np.asarray(message[k], dtype=float) for k in ("root_position", "root_quaternion", "dof"))
        if (p.shape != (3,) or q.shape != (4,) or d.shape != (len(self.addresses),)
                or not all(np.isfinite(v).all() for v in (p, q, d)) or not np.isclose(np.linalg.norm(q), 1, atol=1e-3)):
            raise ValueError("Invalid Decoder reference pose")
        self.data.qpos[:] = self.model.qpos0
        a = self.root_address
        self.data.qpos[a:a+3] = p
        self.data.qpos[a+3:a+7] = q  # Decoder and MuJoCo both use wxyz here.
        self.data.qpos[self.addresses] = d
        self.data.qvel[:] = 0
        self.mj.mj_forward(self.model, self.data)
        self.message = message

    def render(self):
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, width=self.width, height=self.height)
        self.camera.lookat[:] = self.data.qpos[self.root_address:self.root_address+3]
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def reference_label(message, now):
    if not message or "captured_at" not in message:
        return "DECODER REF | waiting for a person"
    age = max(0., now - message["captured_at"])
    status = message["status"].upper()
    if status in ("FRESH", "HELD") and now - message["produced_at"] > .5:
        status = "STALE"
    if "xy_readout" in message:
        mode = "disabled" if message["xy_disabled"] else "hold" if message["xy_bad_frames"] else message["xy_readout"]
        status += " | XY " + mode
    return f"DECODER REF {status} | source {message['source_frame_id']} | age {age*1000:.0f}ms"


class ReferenceDisplay:
    def __init__(self, *, python=None, allowed_cpus=None):
        runtime = ROOT / ".local/video_runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="decoder-ref-", dir=runtime))
        # AF_UNIX path must fit 108 bytes even inside a long worktree path.
        self.socket_path = f"/tmp/rjd-ref-{self.directory.name}.sock"
        self.closed = False
        self.log = (self.directory / "viewer.log").open("w")
        environment = os.environ.copy()
        environment.update(MUJOCO_GL="egl", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        environment.pop(SOCKET_ENV, None)
        if allowed_cpus:
            environment["ROBOJUDO_REF_RENDER_CPUS"] = ",".join(map(str, allowed_cpus))
        self.process = None
        try:
            self.process = subprocess.Popen(
                [str(python or ROOT / ".venv/bin/python"), "-m", "robojudo.video.reference_display",
                 "--serve", str(self.directory), "--socket", self.socket_path],
                cwd=ROOT, env=environment, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 20
            while not (self.directory / "ready.json").exists():
                if self.process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Decoder reference window did not start: " +
                                       (self.directory / "viewer.log").read_text(errors="replace")[-2000:])
                time.sleep(.05)
        except BaseException:
            self.close()
            raise
        logging.getLogger(__name__).info("Decoder reference window ready; log: %s", self.directory)

    def close(self):
        if self.closed:
            return
        self.closed = True
        (self.directory / "stop").touch()
        if self.process is not None:
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.log.close()
        Path(self.socket_path).unlink(missing_ok=True)


def serve(directory, endpoint):
    # This is its own process and GL context, with no controller or robot SDK.
    import cv2
    if os.environ.get("ROBOJUDO_REF_RENDER_CPUS") and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(v) for v in os.environ["ROBOJUDO_REF_RENDER_CPUS"].split(",")})
    directory = Path(directory)
    receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    receiver.bind(endpoint)
    receiver.setblocking(False)
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    scene = latest = None
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)
        drag = [None]
        def mouse(event, x, y, flags, _):
            if event == cv2.EVENT_LBUTTONDOWN:
                drag[0] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                drag[0] = None
            elif event == cv2.EVENT_MOUSEMOVE and drag[0] is not None:
                if scene:
                    scene.camera.azimuth += .4 * (x - drag[0][0])
                    scene.camera.elevation = np.clip(scene.camera.elevation + .3 * (y - drag[0][1]), -85, 20)
                drag[0] = (x, y)
            elif event == cv2.EVENT_MOUSEWHEEL and scene:
                scene.camera.distance = np.clip(scene.camera.distance * (.9 if flags > 0 else 1.1), 1, 8)
        cv2.setMouseCallback(WINDOW, mouse)
        cv2.imshow(WINDOW, np.zeros((540, 960, 3), np.uint8))
        cv2.waitKey(1)
        _json(directory / "ready.json", dict(ready=True, window=WINDOW))
        while not stopping and not (directory / "stop").exists():
            began = time.monotonic()
            for _ in range(128):
                try:
                    packet = receiver.recv(32_000)
                except BlockingIOError:
                    break
                if packet[:1] == b"D" and len(packet) > 9:
                    latest = json.loads(packet[9:])
            if latest and "dof" in latest:
                if scene is None:
                    scene = ReferenceScene(latest["xml"], latest["joint_names"])
                scene.apply(latest)
                picture = scene.render().copy()
            else:
                picture = np.zeros((540, 960, 3), np.uint8)
            picture = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
            cv2.rectangle(picture, (0, 0), (960, 65), (0, 0, 0), -1)
            cv2.putText(picture, reference_label(latest, began), (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 1)
            xyz = "" if not latest or "root_position" not in latest else " | xyz " + ",".join(f"{v:.2f}" for v in latest["root_position"])
            cv2.putText(picture, "Before B/policy" + xyz + " | drag: orbit | wheel: zoom | X: close", (12, 49),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (220,220,220), 1)
            cv2.imshow(WINDOW, picture)
            cv2.waitKey(1)  # No keyboard shortcuts: sim's global controller also sees keys.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(max(0., 1/30 - (time.monotonic() - began)))
    finally:
        if scene:
            scene.close()
        cv2.destroyAllWindows()
        receiver.close()
        Path(endpoint).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    serve(args.serve, args.socket)
