"""Geometry tests plus an optional interactive smoke test on a private Xvfb display.

Run this file directly with --xvfb to also exercise the X11 callbacks.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


def scene():
    return mj.MjModel.from_xml_string("""
    <mujoco>
      <statistic extent="2"/>
      <worldbody>
        <geom name="ground" type="plane" size="0 0 .1"/>
        <body name="torso_link" pos="0 0 .86">
          <freejoint/>
          <geom type="box" size=".11 .14 .24"/>
          <site name="left_palm" pos=".32 .23 .16"/>
          <site name="right_palm" pos=".32 -.23 .16"/>
        </body>
      </worldbody>
    </mujoco>""")


@unittest.skipUnless(__name__ == "__main__", "run this file directly")
class GroundRays(unittest.TestCase):
    def test_camera_projection(self):
        # Compare with actual MuJoCo selection of the plane away from the body.
        m = scene()
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        opt = mj.MjvOption()
        scn = mj.MjvScene(m, maxgeom=64)
        cam = mj.MjvCamera()
        cam.distance, cam.elevation = 4., -36.
        for ortho in (0, 1):
            cam.orthographic = ortho
            for cam.azimuth in (45, 180):
                mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scn)
                for aspect in (1., 1.875):
                    p = Projection(mj.mjv_averageCamera(*scn.camera), aspect)
                    for u, v in ((.23, .52), (.74, .36), (.6, .82)):
                        xyz = np.zeros(3)
                        ids = [np.empty(1, np.int32) for _ in range(3)]
                        self.assertEqual(mj.mjv_select(m, d, opt, aspect, u, 1-v, scn, xyz, *ids), 0)
                        np.testing.assert_allclose(p.ground(u, v), xyz[:2], atol=2e-6)
                    self.assertIsNone(p.ground(-.1, .5))
                    self.assertIsNone(p.ground(.5, np.nan))

    def test_parallel_and_below_camera(self):
        c = mj.MjvGLCamera()
        c.pos[:] = [1., 1., .6]
        c.forward[:], c.up[:] = [1., 0., 0.], [0., 0., 1.]
        c.frustum_bottom, c.frustum_top = -.5, .5
        c.frustum_near, c.frustum_far = .5, 5.
        p = Projection(c, 2.)
        self.assertIsNone(p.ground(.5, .5))
        self.assertIsNone(p.ground(.5, .4))
        self.assertIsNone(p.ground(.5, .501))
        np.testing.assert_allclose(p.ground(.5, 1.), [1.6, 1.])
        np.testing.assert_allclose(p.translation(.05, -.1, 1., 1.), [.015, -.2, .2])


@unittest.skipUnless(__name__ == "__main__" and "--xvfb" in sys.argv, "private Xvfb only")
class WindowChecks(unittest.TestCase):
    def open_window(self, task):
        if not (os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1" and
                os.environ.get("DISPLAY", "").startswith(":") and
                "/xvfb-run." in os.environ.get("XAUTHORITY", "")):
            self.fail("Use xvfb-run with forced software rendering")
        m = scene()
        w = LiveWindow(m, task, "mouse", ("left", "right") if task == "hand" else (), "torso", "UI smoke")
        self.addCleanup(w.close)
        self.xid = str(glfw.get_x11_window(w.window))
        self.send("windowfocus", self.xid, "mousemove", "--window", self.xid, "250", "250",
                  "mousemove", "--window", self.xid, "400", "310")
        self.next_event(w, lambda p: p["focused"] and not p["stop"] and w._last == (400., 310.))
        return w

    @staticmethod
    def send(*events):
        subprocess.run(["xdotool", *events], check=True, timeout=5)

    def next_event(self, w, predicate):
        import time
        start = time.monotonic()
        log = []
        while time.monotonic() - start < 1.:
            packet = w.poll()
            if predicate(packet):
                return packet
            if not log or (packet, w._last) != log[-1]:
                log.append((packet, w._last))
            time.sleep(.01)
        self.fail(f"No event. Changes: {log}")

    def test_walk(self):
        w = self.open_window("walk")
        pose = w.model.qpos0.copy()
        for trim in (None, np.array([.04, .07, .85])):
            w.draw(pose, np.array([1., .1]), trim, "stable | ready")
        self.send("click", "1")
        packet = self.next_event(w, lambda p: p["point"] is not None)
        self.send("key", "w")
        self.next_event(w, lambda p: "W" in p["keys"])
        np.testing.assert_allclose(packet["point"], w._projection.ground(400/1100, 310/740))
        self.assertIsNone(w.poll()["point"])
        self.assertEqual(w.poll()["keys"], [])
        self.send("click", "1", "key", "space")
        p = self.next_event(w, lambda p: p["stop"])
        self.assertIsNone(p["point"])
        self.assertTrue(p["stop"])
        self.send("keydown", "d")
        self.next_event(w, lambda p: "D" in p["keys"])
        w._focus(w.window, False)
        self.assertTrue(w.poll()["stop"])
        self.assertEqual(w.poll()["keys"], [])
        self.send("keyup", "d", "key", "Escape")
        self.next_event(w, lambda p: p["quit"])
        w.close()

    def test_manual_arrow(self):
        w = self.open_window("walk")
        pose = w.model.qpos0.copy()
        for mode in ("keyboard", "joystick"):
            w.mode = mode
            for vx, vy in ((0., 0.), (.6, -.3)):
                target = pose[:2] + .25 * np.array([vx, vy])
                w.draw(pose, target, pose[:3], "stable")
                arrows = [g for g in w.scene.geoms[:w.scene.ngeom]
                          if g.type == mj.mjtGeom.mjGEOM_ARROW]
                self.assertEqual(len(arrows), int(bool(vx or vy)))
            self.send("click", "1")
            self.assertIsNone(w.poll()["point"])

    def test_drag_and_wheel(self):
        w = self.open_window("hand")
        pose = w.model.qpos0.copy()
        pose[3:7] = np.array([1., 0., 0., 1.]) / np.sqrt(2)
        w.draw(pose, np.array([[.32, .2, .16], [.32, -.2, .16]]), pose[:3], "192m | BOTH")
        for key in "123qer":
            self.send("key", key)
            self.next_event(w, lambda p: key.upper() in p["keys"])
        self.send("mousedown", "1", "mousemove", "--window", self.xid, "430", "290", "mouseup", "1")
        packet = self.next_event(w, lambda p: any(p["drag"]))
        delta = w._projection.translation(30/1100, -20/740, w._depth)
        np.testing.assert_allclose(packet["drag"], [delta[1], -delta[0], delta[2]], atol=1.e-7)
        self.assertEqual(w.poll()["drag"], [0., 0., 0.])
        self.send("click", "4")
        packet = self.next_event(w, lambda p: any(p["drag"]))
        self.assertAlmostEqual(np.linalg.norm(packet["drag"]), .015, places=6)
        before = w.camera.azimuth
        self.send("mousedown", "3", "mousemove", "--window", self.xid, "470", "340", "mouseup", "3")
        packet = self.next_event(w, lambda p: w.camera.azimuth != before)
        self.assertEqual(packet["drag"], [0., 0., 0.])


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "scripts"), str(root / "robojudo/tasks")]
    from setup_ufo_tasks import use_task_mujoco
    mj = use_task_mujoco()
    from live_window import LiveWindow, Projection, glfw

    unittest.main(argv=[x for x in sys.argv if x != "--xvfb"], verbosity=2)
