"""Bounded operator inputs. No robot, model, DDS or rendering ownership."""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

import numpy as np


_BUTTONS = ("A", "B", "X", "Y", "R2")
_AXES = ("LeftX", "LeftY", "RightX", "RightY")
_G1 = ("R1", "L1", "Start", "Select", "R2", "L2", "F1", "F2",
       "A", "B", "X", "Y", "Up", "Right", "Down", "Left")
_ZERO = (0., 0., 0., 0.)


@dataclass
class EditSample:
    buttons: dict
    move: np.ndarray = field(default_factory=lambda: np.zeros(2))
    yaw_rate: float = 0.
    trim: int = 0
    hands: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))
    reset: bool = False
    reason: str = ""


def _axes(values):
    lx, ly, rx, ry = map(float, values)
    if not all(abs(v) <= 1.05 for v in (lx, ly, rx, ry)):
        raise ValueError("invalid stick")
    return tuple(math.copysign(min(1., max(0., (abs(v)-.12)/.88)), v)
                 for v in (lx, ly, rx, ry))


def _g1(snapshot, now):
    # Same packet and bit ordering as unitreeRemoteController.parse. The old
    # ctrl queue can contain an earlier axis sample than these button levels.
    if len(snapshot.remote) != 40 or not 0 <= now - snapshot.received_at <= .10:
        raise ValueError("missing or stale G1 snapshot")
    bits, lx, rx, ry, ly = struct.unpack_from("<Hfff4xf", snapshot.remote, 2)
    return {name for i, name in enumerate(_G1) if bits & (1 << i)}, (lx, ly, rx, ry)


class EditInput:
    """One poll per control cycle. Buttons are levels, trim is a signed step."""

    WINDOW_TIMEOUT = 8.

    def __init__(self, source="keyboard", mouse=False, real=False, clock=time.monotonic, affinity=None):
        if source not in ("unitree", "keyboard", "joystick"):
            raise ValueError("unknown UFO input source")
        self.source, self.real, self.clock = source, real, clock
        self.mode, self.armed, self.trim_armed = None, False, False
        self._window = self._socket = self._packet = None
        self._closed = False
        self._started = None
        if source != "unitree" or mouse:
            # No display or input library is touched on G1-only hosts.
            cpus = set()
            if affinity is not None and hasattr(os, "sched_getaffinity"):
                cpus = set(affinity) - os.sched_getaffinity(0)
            self._socket, child = socket.socketpair(type=socket.SOCK_DGRAM)
            try:
                with child:
                    self._window = subprocess.Popen(
                        [sys.executable, "-B", str(Path(__file__).with_name("ufo_edit_window.py")),
                         str(child.fileno()), source, str(int(mouse)), str(int(real)),
                         *map(str, sorted(cpus))], pass_fds=(child.fileno(),))
                if real:
                    self._wait_ready()
                self._socket.setblocking(False)
            except BaseException:
                self.close()
                raise

    def _wait_ready(self):
        # Before hardware arming, wait for the first successful render and
        # controller read. Neither keyboard focus nor a button press is needed.
        # Normal frame delivery still starts on poll, after policy setup.
        deadline = time.monotonic() + self.WINDOW_TIMEOUT
        self._socket.settimeout(.05)
        while time.monotonic() < deadline:
            if self._window.poll() is not None:
                raise RuntimeError(f"UFO {self.source} input window failed to initialize")
            try:
                reply = self._socket.recv(512)
            except socket.timeout:
                continue
            if reply != b"ready" or self._window.poll() is not None:
                raise RuntimeError(f"UFO {self.source} input preflight failed")
            return
        raise RuntimeError(f"UFO {self.source} input window startup timeout")

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._socket is not None:
            self._socket.close()
        if self._window is not None:
            if self._window.poll() is None:
                self._window.terminate()
                try:
                    self._window.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    self._window.kill()
                    self._window.wait()

    def _read_window(self):
        # Only messages from our own child on a private socketpair are valid.
        # Keep a tap even if both its press and release arrived in this tick.
        pressed = set()
        lost_focus = False
        if self._window.poll() is not None:
            raise ValueError("input window closed")
        if self._started is None:
            self._socket.send(b"start")
            self._started = self.clock()
        for _ in range(16):
            try:
                frame = json.loads(self._socket.recv(2048))
            except BlockingIOError:
                break
            stamp = frame["time"]
            if not math.isfinite(stamp) or stamp > self.clock() + .001:
                raise ValueError("invalid input clock")
            previous, self._packet = self._packet, frame
            if previous is not None and not 0 <= stamp - previous["time"] <= .20:
                raise ValueError("input clock gap")
            pressed.update(frame["keys"])
            lost_focus |= not frame["focused"]
        else:
            raise ValueError("input window backlog")
        p = self._packet
        if p is None:
            if self.clock() - self._started > self.WINDOW_TIMEOUT:
                raise ValueError("input window did not start")
            return set(), _ZERO, np.zeros((2, 3)), "waiting for input window"
        if self.clock() - p["time"] > .20:
            raise ValueError("input window timeout")
        keys = set(p["keys"]) | pressed.intersection((*_BUTTONS, "[", "]", "Reset"))
        if lost_focus or not p["focused"]:
            return keys & {"R2"}, _ZERO, np.zeros((2, 3)), "focus lost"
        hands = np.asarray(p["hands"], dtype=float)
        if hands.shape != (2, 3) or not np.isfinite(hands).all():
            raise ValueError("invalid hand offset")
        return keys, p["axes"], hands, ""

    def _neutral(self, reason, stop=False):
        self.armed = self.trim_armed = False
        return EditSample(dict.fromkeys(_BUTTONS, False) | {"R2": stop}, reset=True, reason=reason)

    def poll(self, ctrl, mode, remote=None):
        if self._closed:
            return self._neutral("input closed", True)
        if mode not in ("inactive", "walk", "video"):
            raise ValueError("unknown UFO mode")
        try:
            keys, raw = set(), _ZERO
            if self.real and remote is None:
                raise ValueError("missing G1 snapshot")
            if self.real or remote is not None:
                keys, raw = _g1(remote, self.clock())
            elif self.source == "unitree":
                # Optional simulated UnitreeCtrl. Never permits real commands
                # to bypass the timestamped G1 lowstate.
                fixture = ctrl["UnitreeCtrl"]
                keys = {name for name, value in fixture["buttons"].items() if value}
                raw = tuple(fixture["axes"][name] for name in _AXES)
            # Keep draining the bounded UI socket even during a held R2.
            # No UI event can override the G1 emergency stop.
            ui, axes, hands, reason = (self._read_window() if self._window is not None
                                       else (set(), _ZERO, np.zeros((2, 3)), ""))
            if "R2" in keys or "R2" in ui:
                return self._neutral("R2", True)
            if reason:
                return self._neutral(reason)
            if self.source == "unitree":
                keys.update(ui.intersection({"Drag", "Reset"}))
            else:
                raw = axes
                # Physical A/B/X/Y are mandatory on a real G1.
                keys = (keys.intersection(_BUTTONS) | ui.difference(_BUTTONS)) if self.real else ui
            axes = _axes(raw)
            trim_axis = float(raw[2])
        except (AttributeError, KeyError, OSError, TypeError, ValueError, struct.error) as exc:
            return self._neutral(str(exc) or "input failure", True)

        if mode != self.mode:
            self.mode, self.armed, self.trim_armed = mode, False, False
        buttons = {name: name in keys for name in _BUTTONS}
        if not self.armed:
            if keys or any(axes) or hands.any():
                return self._neutral("release controls")
            self.armed = True
        if mode == "inactive" or any(buttons.values()) or "Reset" in keys or "Left" in keys:
            self.trim_armed = False
            if "Reset" in keys or "Left" in keys:
                self.armed = False
            return EditSample(buttons, reset=True)

        lx, ly, rx, ry = axes
        sample = EditSample(buttons)
        sample.move[:] = (ly, -lx)
        sample.move /= max(1., math.hypot(lx, ly))
        sample.move *= (.55, .35) if mode == "walk" else .25

        select = ("L1" in keys, "R1" in keys)
        if any(select):
            # Do not issue an accidental turn when a bumper is released.
            self.trim_armed = False
            for i, active in enumerate(select):
                if active:
                    hands[i] += .10 * np.array([("Up" in keys) - ("Down" in keys), -rx, ry])
        else:
            if abs(trim_axis) <= .20 and not keys.intersection(("[", "]")):
                self.trim_armed = True
            if self.trim_armed:
                if mode == "walk":
                    sample.yaw_rate = -.8 * rx
                elif abs(trim_axis) >= .50 or keys.intersection(("[", "]")):
                    sample.trim = (int(rx > 0) - int(rx < 0) if abs(trim_axis) >= .50
                                   else ("]" in keys) - ("[" in keys))
                    self.trim_armed = False
        if mode == "video":
            sample.hands[:] = hands / np.maximum(1., np.linalg.norm(hands, axis=1, keepdims=True)/.10)
        return sample
