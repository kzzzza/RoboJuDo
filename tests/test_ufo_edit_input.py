"""Operator controls. Optional --xvfb exercises an isolated real desktop child."""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo" / "controller"))
from ufo_edit_input import EditInput
sys.path.pop(0)


def packet(bits=0, lx=0., ly=0., rx=0., ry=0., stamp=5.):
    raw = bytearray(40)
    struct.pack_into("<Hfffff", raw, 2, bits, lx, rx, ry, 0., ly)
    return SimpleNamespace(remote=bytes(raw), received_at=stamp)


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.now = 5.
        self.e = EditInput("unitree", real=True, clock=lambda: self.now)
        self.addCleanup(self.e.close)

    def sample(self, mode="video", **kw):
        return self.e.poll({}, mode, packet(**kw))

    def test_real_same_cycle_no_stale_queue(self):
        self.assertIsNone(self.e._window)
        self.sample("walk")
        old = {"UnitreeCtrl": {"buttons": {"A": True}, "axes": {"LeftY": -1.}}}
        s = self.e.poll(old, "walk", packet(ly=1., rx=-1.))
        np.testing.assert_allclose(s.move, [.55, 0.])
        self.assertFalse(s.buttons["A"])
        self.assertAlmostEqual(s.yaw_rate, .8)
        self.assertLess(self.sample("walk", lx=1.).move[1], 0.)
        self.assertTrue(self.e.poll(old, "walk").buttons["R2"])

    def test_modes_and_emergency(self):
        for i, name in enumerate("ABXY", 8):
            self.sample("inactive")
            s = self.sample("inactive", bits=1 << i)
            self.assertTrue(s.buttons[name])
            self.assertTrue(s.reset)
        s = self.sample("walk", bits=0xffff, ly=1.)
        self.assertTrue(s.buttons["R2"])
        self.assertEqual(sum(s.buttons.values()), 1)
        self.assertFalse(s.move.any())
        self.assertTrue(self.sample("walk", ly=1.).reason)
        self.sample("walk")
        self.assertGreater(self.sample("walk", ly=1.).move[0], 0.)
        self.assertTrue(self.sample("video", ly=1.).reset)
        self.assertFalse(self.sample("video", ly=1.).move.any())
        self.sample()
        self.assertGreater(self.sample(ly=1.).move[0], 0.)

    def test_trim_and_palm(self):
        self.sample()
        self.assertEqual(self.sample(rx=1.).trim, 1)
        self.assertEqual(self.sample(rx=-1.).trim, 0)
        self.sample()
        self.assertEqual(self.sample(rx=-1.).trim, -1)
        s = self.sample(bits=2 | (1 << 12), ly=1., rx=-1., ry=1.)
        np.testing.assert_allclose(s.move, [.25, 0.])
        self.assertTrue((s.hands[0] > 0.).all())
        self.assertAlmostEqual(np.linalg.norm(s.hands[0]), .10)
        self.assertFalse(s.hands[1].any())
        self.assertEqual(self.sample(rx=.95).trim, 0)
        self.assertFalse(self.sample().hands.any())
        self.assertLess(self.sample(bits=1, ry=-1.).hands[1, 2], 0.)
        self.assertTrue(self.sample(bits=1 << 15).reset)

    def test_fail_closed(self):
        self.sample()
        for remote in (packet(stamp=4.8), packet(stamp=6.),
                       packet(rx=float("nan")), packet(lx=1.8), None,
                       SimpleNamespace(remote=b"bad", received_at=5.)):
            s = self.e.poll({}, "walk", remote)
            self.assertTrue(s.reason and s.buttons["R2"])
            self.assertFalse(s.move.any() or s.hands.any())

    def connect(self, real=False):
        self.e.real, self.e.source = real, "keyboard"
        self.e._window = Mock()
        self.e._window.poll.return_value = None
        self.e._socket, self.sender = socket.socketpair(type=socket.SOCK_DGRAM)
        self.e._socket.setblocking(False)
        self.addCleanup(self.sender.close)

    def send(self, keys=(), focused=True, axes=(0.,)*4, hands=((0.,)*3,)*2):
        frame = dict(time=self.now, keys=keys, focused=focused, axes=axes, hands=hands)
        self.sender.send(json.dumps(frame).encode())

    def test_keyboard_focus_tap_and_timeout(self):
        self.connect()
        p = lambda: self.e.poll({}, "video")
        self.send()
        p()
        self.send(keys=["A"])
        self.send()
        self.assertTrue(p().buttons["A"])
        self.assertFalse(p().buttons["A"])
        self.send(axes=[0, 1, 0, 0])
        self.assertTrue(p().move.any())
        self.send(focused=False)
        self.send(axes=[0, 1, 0, 0])
        self.assertEqual(p().reason, "focus lost")
        self.assertFalse(p().move.any())
        self.send()
        p()
        self.send(keys=["]"])
        self.assertEqual(p().trim, 1)
        self.assertEqual(p().trim, 0)
        self.now += .25
        self.assertTrue(p().buttons["R2"])
        self.e._window.poll.return_value = 0
        self.assertTrue(p().buttons["R2"])

    def test_priority_and_real_arm(self):
        self.connect(real=True)
        self.send()
        self.sample()
        self.send(keys=["A"])
        self.assertFalse(self.sample().buttons["A"])
        self.assertTrue(self.sample(bits=256).buttons["A"])
        self.send(focused=False)
        self.assertTrue(self.sample(bits=16).buttons["R2"])
        self.send(keys=["R2"])
        self.assertTrue(self.sample().buttons["R2"])

    def test_held_g1_stop_with_mouse(self):
        self.connect(real=True)
        self.e.source = "unitree"
        for _ in range(50):
            self.send(keys=["Drag"], hands=[[.10, 0., 0.], [0., 0., 0.]])
            s = self.sample(bits=16, ly=.9)
            self.assertTrue(s.buttons["R2"])
            self.assertFalse(s.move.any() or s.hands.any())
        self.send(keys=["Drag"])
        self.assertEqual(self.sample().reason, "release controls")
        self.send()
        self.assertFalse(self.sample().reason)
        self.send(keys=["Reset"])
        self.assertTrue(self.sample(ly=.9).reset)

    def test_ui_start_deadline_and_gap(self):
        self.connect()
        p = lambda: self.e.poll({}, "walk")
        self.assertFalse(p().buttons["R2"])
        self.now += 9.
        self.assertTrue(p().buttons["R2"])
        self.send()
        self.assertFalse(p().reason)
        self.now += .30
        self.send(axes=[0., 1., 0., 0.])
        self.assertTrue(p().buttons["R2"])
        self.assertFalse(p().move.any())
        self.send()
        self.assertFalse(p().reason)

    def test_window_affinity_arguments(self):
        for original, expected in ((None, []), ({2}, []), ({3, 1, 2}, ["1", "3"])):
            with patch.object(os, "sched_getaffinity", return_value={2}, create=True), \
                    patch("ufo_edit_input.subprocess.Popen") as popen:
                e = EditInput("keyboard", affinity=original)
                self.addCleanup(e.close)
                self.assertEqual(popen.call_args.args[0][7:], expected)
                e.close()

    def test_real_ui_preflight_fails_closed(self):
        for source in ("unitree", "joystick", "keyboard"):
            child = Mock()
            child.poll.return_value = None
            with patch("ufo_edit_input.subprocess.Popen", return_value=child), \
                    patch.object(EditInput, "WINDOW_TIMEOUT", .02):
                with self.assertRaisesRegex(RuntimeError, "startup timeout"):
                    EditInput(source, real=True, mouse=(source == "unitree"))
                child.terminate.assert_called_once()
                child.wait.assert_called_once()
        with patch("ufo_edit_input.subprocess.Popen") as popen:
            e = EditInput("unitree", real=True)
            e.close()
            popen.assert_not_called()

    def test_usb_mapping(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robojudo" / "controller"))
        try:
            import ufo_edit_window as ui
        finally:
            sys.path.pop(0)
        b = [0]*15
        b[0] = b[4] = b[11] = 1
        state = SimpleNamespace(buttons=b, axes=[.12, -.4, -.5, -.6, -1., 1.])
        keys, axes = ui.gamepad(state)
        self.assertEqual(keys, {"A", "L1", "R2", "Up"})
        self.assertEqual(axes, (.12, .4, -.5, .6))
        state.axes[-1] = float("nan")
        with self.assertRaises(ValueError):
            ui.gamepad(state)


@unittest.skipUnless(__name__ == "__main__" and "--xvfb" in sys.argv, "private Xvfb only")
class Desktop(unittest.TestCase):
    def setUp(self):
        self.assertTrue(os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1" and
                        "/xvfb-run." in os.environ.get("XAUTHORITY", "") and
                        os.environ.get("DISPLAY", "").startswith(":"))

    def test_real_window_start_without_focus(self):
        # No G1, DDS or policy initialization. Do not issue windowfocus.
        for source in ("keyboard", "unitree"):
            e = EditInput(source, mouse=True, real=True, affinity=os.sched_getaffinity(0))
            self.addCleanup(e.close)
            self.assertIsNone(e._window.poll())
            self.assertFalse(e._socket.getblocking())
            time.sleep(.25)
            self.assertFalse(e.poll({}, "walk", packet(stamp=time.monotonic())).buttons["R2"])
            e.close()

    def test_real_display_failure(self):
        with patch.dict(os.environ, DISPLAY="", WAYLAND_DISPLAY=""):
            with self.assertRaisesRegex(RuntimeError, "window failed to initialize"):
                EditInput("keyboard", real=True)

    def test_input_process(self):
        e = EditInput("keyboard", mouse=True)
        self.addCleanup(e.close)
        elapsed = []

        def wait(check):
            end = time.monotonic() + 5.
            while time.monotonic() < end:
                t = time.perf_counter()
                s = e.poll({}, "video")
                elapsed.append(1000*(time.perf_counter()-t))
                if check(s):
                    return
                time.sleep(.020)
            self.fail(str(s))

        def send(*args):
            return subprocess.check_output(["xdotool", *args], timeout=5).decode().strip()

        wait(lambda s: s.reason != "waiting for input window")
        xid = send("search", "--name", "^UFO edit controls$")
        send("windowfocus", xid, "mousemove", "--window", xid, "350", "160")
        wait(lambda s: not s.reason)
        send("keydown", "Up", "mousedown", "1")
        wait(lambda s: s.move[0] > .20)
        send("mousemove", "--window", xid, "310", "110")
        wait(lambda s: s.move[0] > .20 and s.hands[0, 1] > .03 and s.hands[0, 2] > .04)
        if "--timing" in sys.argv:
            timings = []
            for i in range(500):
                time.sleep(.020)
                t = time.perf_counter()
                s = e.poll({}, "video")
                timings.append(1000*(time.perf_counter()-t))
                self.assertFalse(s.reason)
                self.assertGreater(s.move[0], .20)
                self.assertGreater(s.hands[0, 1], .03)
            print("Active keyboard + mouse poll ms: n=500 P50=%.4f P99=%.4f max=%.4f" %
                  tuple(np.percentile(timings, (50, 99, 100))))
        send("mouseup", "1", "keyup", "Up")
        wait(lambda s: not s.reason and not s.move.any() and not s.hands.any())
        send("keydown", "2", "keydown", "i")
        wait(lambda s: s.hands[1, 0] > .08)
        send("keyup", "i", "keyup", "2", "key", "space")
        wait(lambda s: s.buttons["R2"] and s.reason == "R2")
        send("key", "Escape")
        wait(lambda s: s.buttons["R2"] and s.reason == "input window closed")
        print("UI poll ms: n=%d P50=%.4f P99=%.4f max=%.4f" %
              (len(elapsed), *np.percentile(elapsed, (50, 99, 100))))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
