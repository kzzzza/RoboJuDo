"""Nonblocking 256-D reference source for UFO and future latent policies."""

import json
import os
import socket
import time
from pathlib import Path

import numpy as np

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
from robojudo.video.latent_packet import MAX_PACKET_BYTES, VARIANTS, decode_packet
from robojudo.video import ufo_trace as trace
from robojudo.video.latent_transport import LatestTcpReceiver


@ctrl_registry.register
class LatentCtrl(Controller):
    cfg_ctrl: LatentCtrlCfg

    def __init__(self, cfg_ctrl: LatentCtrlCfg, env=None, device="cpu"):
        super().__init__(cfg_ctrl, env, device)
        if cfg_ctrl.variant not in VARIANTS:
            raise ValueError(f"Unsupported latent variant: {cfg_ctrl.variant}")
        self.socket = None
        self.tcp_receiver = None
        self.tcp_session = -1
        self.source_session = None
        self.z = None
        self.root_position = self.root_quaternion = None
        self.frame_id = -1
        self.source_frame_id = -1
        self.sample_time = None
        self.capture_time = None
        self.produced_time = None
        self.received_time = None
        self.ended = False
        self.person_lost = False
        self.held = False
        self.playing = bool(env is not None and env.cfg_env.is_sim)
        self.play_time = 0.0
        if cfg_ctrl.source == "file":
            root = Path(cfg_ctrl.z_dir).expanduser()
            metadata = root / "latent_metadata.json"
            if metadata.exists() and json.loads(metadata.read_text()).get("variant") != cfg_ctrl.variant:
                raise ValueError(f"Latent variant mismatch in {metadata}")
            self.zs = np.load(root / "z.npy", allow_pickle=False)
            self.timestamps = np.load(root / "timestamps.npy", allow_pickle=False)
            if (self.zs.dtype != np.float32 or self.zs.ndim != 2 or self.zs.shape[1] != 256
                    or len(self.zs) == 0 or self.timestamps.shape != (len(self.zs),)
                    or not np.all(np.isfinite(self.zs)) or not np.all(np.isfinite(self.timestamps))
                    or np.any(np.diff(self.timestamps) <= 0)):
                raise ValueError("Invalid z.npy / timestamps.npy")
            if not np.allclose(np.linalg.norm(self.zs, axis=1), 16.0, atol=1e-3):
                raise ValueError("Unexpected UFO latent norm")
        elif cfg_ctrl.source == "socket":
            self.zs = None
            self.timestamps = None
            path = Path(cfg_ctrl.socket_path)
            if path.exists():
                raise FileExistsError(f"Latent socket already exists: {path}")
            self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.socket.bind(str(path))
            os.chmod(path, 0o600)
            self.socket.setblocking(False)
        elif cfg_ctrl.source == "tcp":
            self.zs = None
            self.timestamps = None
            self.tcp_receiver = LatestTcpReceiver(cfg_ctrl.tcp_port)
        else:
            raise ValueError(f"Unknown latent source: {cfg_ctrl.source}")
        self.reset()
        from robojudo.video.visual_reset import ENV, VisualResetClient
        endpoint = os.environ.get(ENV)
        self.visual_reset = VisualResetClient(self.socket, endpoint) if self.socket and endpoint else None

    @property
    def supports_visual_reset(self):
        return getattr(self, 'visual_reset', None) is not None

    def request_visual_reset(self):
        self.reset()
        return self.visual_reset.request()

    def reset(self):
        self._editable = None
        self._edit_cutoff = time.monotonic()
        self.play_time = 0.0
        self.ended = False
        self.person_lost = False
        self.held = False
        self.root_position = self.root_quaternion = None
        if self.zs is not None:
            self.frame_id = 0
            self.z = self.zs[0].copy()
        else:
            self.frame_id = -1
            self.source_session = None
            self.source_frame_id = -1
            self.sample_time = None
            self.z = None
            self.capture_time = None
            self.produced_time = None
            self.received_time = None

    def set_playing(self, enabled: bool):
        self.playing = bool(enabled)

    def _poll_socket(self):
        from robojudo.video.visual_reset import ACK
        reset = getattr(self, 'visual_reset', None)
        if reset:
            reset.retry()
        while True:
            try:
                packet = self.socket.recv(MAX_PACKET_BYTES + 1)
            except BlockingIOError:
                break
            if packet.startswith(ACK):
                if reset:
                    reset.acknowledge(packet)
                continue
            try:
                item = decode_packet(packet)
            except ValueError:
                if packet.startswith(b"RZ04") and self._editable is not None:
                    self.z = self._editable = None
                    self.root_position = self.root_quaternion = None
                continue
            if trace.enabled:
                trace.packet("receive", item, transport="local")
            if item.variant != self.cfg_ctrl.variant:
                continue
            if reset and not reset.accept(item):
                continue
            if item.qpos is not None:
                if item.capture_time < self._edit_cutoff or item.produced_time > time.monotonic():
                    continue
                # Only extend a hold for the exact previously accepted observation.
                if item.held and (self._editable is None or item.session_id != self.source_session
                                  or item.capture_time != self.capture_time
                                  or item.source_frame_id != self.source_frame_id):
                    continue
            if item.session_id != self.source_session:
                self._editable = None
                self.source_session = item.session_id
                self.frame_id = -1
                self.z = None
                self.root_position = self.root_quaternion = None
                self.person_lost = False
            if item.sequence <= self.frame_id:
                if item.eof and item.sequence == self.frame_id:
                    self.ended = True
                continue
            if item.person_lost:
                self._editable = None
                self._edit_cutoff = max(self._edit_cutoff, item.capture_time)
                self.z = None
                self.root_position = self.root_quaternion = None
                self.frame_id = item.sequence
                self.source_frame_id = item.source_frame_id
                self.sample_time = item.sample_time
                self.capture_time = item.capture_time
                self.produced_time = item.produced_time
                self.received_time = time.monotonic()
                self.ended = False
                self.held = False
                self.person_lost = True
                # Deliver this state transition before a newer z in the socket.
                return
            if not np.isclose(np.linalg.norm(item.z), 16.0, atol=1e-3):
                if item.qpos is not None:
                    self.z = self._editable = None
                    self.root_position = self.root_quaternion = None
                continue
            self._editable = item if item.qpos is not None else None
            self._edit_cutoff = max(self._edit_cutoff, item.capture_time)
            self.held = item.held
            self.z = item.z
            self.root_position, self.root_quaternion = item.root_position, item.root_quaternion
            self.person_lost = False
            self.frame_id = item.sequence
            self.source_frame_id = item.source_frame_id
            self.sample_time = item.sample_time
            self.capture_time = item.capture_time
            self.produced_time = item.produced_time
            self.received_time = time.monotonic()
            self.ended = item.eof
            if reset and reset.request_id and not item.person_lost and not item.held and not item.eof:
                reset.ready = True

    def _poll_tcp(self):
        active_session = self.tcp_receiver.active_session()
        if active_session != self.tcp_session:
            self.tcp_session = active_session
            self.frame_id = -1
            self.source_session = None
            self.source_frame_id = -1
            self.sample_time = None
            self.z = None
            self.capture_time = None
            self.produced_time = None
            self.received_time = None
            self.ended = False
            self.person_lost = False
        latest = self.tcp_receiver.get_latest()
        if latest is None:
            return
        session, item, received_time = latest
        if session != active_session:
            return
        if item.session_id != self.source_session:
            self.source_session = item.session_id
            self.frame_id = -1
            self.z = None
            self.person_lost = False
        if item.sequence <= self.frame_id:
            if item.eof and item.sequence == self.frame_id:
                self.ended = True
            return
        if item.person_lost and item.variant == self.cfg_ctrl.variant:
            self.z = None
            self.frame_id = item.sequence
            self.source_frame_id = item.source_frame_id
            self.sample_time = item.sample_time
            self.capture_time = item.capture_time
            self.produced_time = item.produced_time
            self.received_time = received_time
            self.ended = False
            self.held = False
            self.person_lost = True
            return
        if item.variant != self.cfg_ctrl.variant or not np.isclose(np.linalg.norm(item.z), 16.0, atol=1e-3):
            self.z = None
            self.frame_id = item.sequence
            return
        self.held = item.held
        self.z = item.z
        self.person_lost = False
        self.frame_id = item.sequence
        self.source_frame_id = item.source_frame_id
        self.sample_time = item.sample_time
        self.capture_time = item.capture_time
        self.produced_time = item.produced_time
        self.received_time = received_time
        self.ended = item.eof

    def get_data(self):
        if self.zs is not None:
            index = int(np.searchsorted(self.timestamps, self.play_time, side="right") - 1)
            self.frame_id = max(0, min(index, len(self.zs) - 1))
            self.z = self.zs[self.frame_id].copy()
            self.ended = self.play_time > float(self.timestamps[-1]) + self.cfg_ctrl.control_dt * 0.5
            return {"z": self.z, "valid": True, "ended": self.ended,
                    "person_lost": False, "xy_valid": False,
                    "frame_id": self.frame_id, "age": 0.0, "capture_time": None,
                    "produced_time": None, "sample_time": float(self.timestamps[self.frame_id]),
                    "source_frame_id": self.frame_id, "session_id": None}
        if self.tcp_receiver is not None:
            self._poll_tcp()
        else:
            self._poll_socket()
        now = time.monotonic()
        age = float("inf") if self.capture_time is None else max(0.0, now - self.capture_time)
        idle = float("inf") if self.received_time is None else now - self.received_time
        max_age = self.cfg_ctrl.max_age_seconds
        held = getattr(self, "held", False)
        freshness_time = self.produced_time if held else self.capture_time
        freshness_age = float("inf") if freshness_time is None else now - freshness_time
        valid = (self.z is not None and 0 <= freshness_age <= max_age
                 and idle <= self.cfg_ctrl.stale_seconds)
        if self.tcp_receiver is not None:
            valid = valid and self.tcp_receiver.link_ready()
        reset = getattr(self, 'visual_reset', None)
        extra = {"xy_valid": False}
        edit = getattr(self, "_editable", None)
        if valid and edit is not None and not self.ended and age <= max_age:
            extra.update(xy_valid=edit.xy_valid, qpos=edit.qpos.copy(), state=edit.state.copy(),
                         privileged_state=edit.privileged_state.copy())
        return {**extra, "z": self.z.copy() if valid else None, "valid": valid, "ended": self.ended,
                "visual_reset_id": reset.request_id if reset else None,
                "visual_reset_ready": bool(reset and reset.ready and valid),
                "person_lost": self.person_lost,
                "frame_id": self.frame_id, "age": age, "capture_time": self.capture_time,
                "held": held, "freshness_age": freshness_age,
                "idle": idle, "max_age_seconds": max_age,
                "stale_seconds": self.cfg_ctrl.stale_seconds,
                "produced_time": self.produced_time, "sample_time": self.sample_time,
                "source_frame_id": self.source_frame_id, "session_id": self.source_session,
                "root_position": None if not valid or self.root_position is None else self.root_position.copy(),
                "root_quaternion": None if not valid or self.root_quaternion is None else self.root_quaternion.copy()}

    def post_step_callback(self, commands=None):
        if self.zs is not None and self.playing and not self.ended:
            self.play_time += self.cfg_ctrl.control_dt

    def shutdown(self):
        if self.socket is not None:
            self.socket.close()
            Path(self.cfg_ctrl.socket_path).unlink(missing_ok=True)
        if self.tcp_receiver is not None:
            self.tcp_receiver.close()
