"""GLFW input and rendering for the stand-alone G1 simulation viewer.

The window runs on the GUI process's main thread. It never actuates the
robot, reads a policy, or supplies simulator state to the estimator.
"""
import glfw
import mujoco as mj
import numpy as np


GOLD = (1., .70, .09, 1.)
CYAN = (.04, .88, .97, 1.)
VIOLET = (.81, .48, 1., 1.)
KEYS = {getattr(glfw, "KEY_" + key): key for key in (*"WASDQER123", "SPACE")}


class Projection:
    """Use the displayed mono camera and framebuffer shape, including HiDPI."""

    def __init__(self, camera, aspect):
        self.origin = camera.pos.astype(float)
        self.forward = camera.forward.astype(float)
        self.up = camera.up.astype(float)
        self.right = np.cross(self.forward, self.up)
        self.near = camera.frustum_near
        self.far = camera.frustum_far
        self.ortho = bool(camera.orthographic)
        self.width = (camera.frustum_top - camera.frustum_bottom) * aspect
        self.height = camera.frustum_top - camera.frustum_bottom
        self.center = (self.right * camera.frustum_center +
                       self.up * (camera.frustum_top + camera.frustum_bottom) / 2)

    def ground(self, u, v):
        """Intersect a normalized top-left cursor ray with world Z=0."""
        if not (0 <= u <= 1 and 0 <= v <= 1):
            return None
        offset = (self.center + (u - .5) * self.width * self.right +
                  (.5 - v) * self.height * self.up)
        start = self.origin + offset if self.ortho else self.origin
        ray = self.forward if self.ortho else self.forward + offset / self.near
        if ray[2] >= -1e-6:
            return None
        depth = -start[2] / ray[2]
        if not self.near <= depth <= self.far:
            return None
        return (start + depth * ray)[:2].tolist()

    def translation(self, du, dv, depth, scroll=0.):
        """Screen delta in a plane through the palms plus wheel along the ray."""
        scale = 1. if self.ortho else depth / self.near
        return ((du * self.width * self.right - dv * self.height * self.up) * scale +
                scroll * .015 * self.forward)


def _mark(scene, pos, rgb, radius, end=None):
    if scene.ngeom >= scene.maxgeom:
        return
    if end is not None and np.linalg.norm(pos - end) < 1.e-6:
        return
    g = scene.geoms[scene.ngeom]
    kind = mj.mjtGeom.mjGEOM_SPHERE if end is None else mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(g, kind, np.full(3, radius), pos, np.eye(3).ravel(), np.asarray(rgb, np.float32))
    if end is not None:
        mj.mjv_connector(g, kind, radius, pos, end)
    scene.ngeom += 1


class LiveWindow:
    def __init__(self, model, task, mode, sides, frame, title):
        self.model, self.task, self.mode = model, task, mode
        self.sides, self.frame = tuple(sides), frame
        self._projection = None
        self._rotation = np.eye(3)
        self._depth = 1.
        self._down, self._press = set(), set()
        self._point = self._last = None
        self._left = self._right = self._stop = self._quit = False
        self._drag = np.zeros(3)
        self.window = self.context = None
        self._active = False
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed. Run the interactive task on a desktop display.")
        self._active = True
        try:
            self.window = w = glfw.create_window(1100, 740, title, None, None)
            if not w:
                raise RuntimeError("GLFW could not create the MuJoCo window")
            glfw.make_context_current(w)
            glfw.swap_interval(0)
            self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
            self.data = mj.MjData(model)
            self.torso = model.body("torso_link").id
            self.palms = [model.site(side + "_palm").id for side in self.sides]
            self.scene = mj.MjvScene(model, maxgeom=1000)
            self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            self.options = mj.MjvOption()
            self.options.geomgroup[3] = 0
            self.options.sitegroup[:] = 0
            self.camera = mj.MjvCamera()
            self.camera.type = mj.mjtCamera.mjCAMERA_FREE
            hand = self.task == "hand"
            self.camera.distance = 2.15 if hand else 4.4
            self.camera.azimuth = 150 if hand else 42
            self.camera.elevation = -12 if hand else -38
            self._focused = bool(glfw.get_window_attrib(w, glfw.FOCUSED))
            glfw.set_key_callback(w, self._key)
            glfw.set_window_focus_callback(w, self._focus)
            glfw.set_mouse_button_callback(w, self._button)
            glfw.set_cursor_pos_callback(w, self._move)
            glfw.set_scroll_callback(w, self._scroll)
        except BaseException:
            self.close()
            raise

    def _reset(self):
        self._down.clear()
        self._press.clear()
        self._left = self._right = False
        self._last = self._point = None
        self._drag.fill(0)

    def _focus(self, w, active):
        self._focused = bool(active)
        if not active:
            self._stop = True
            self._reset()

    def _key(self, w, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            self._quit = True
        if key not in KEYS or not self._focused:
            return
        name = KEYS[key]
        if action == glfw.PRESS:
            if name == "SPACE":
                self._stop = True
                self._reset()
            self._down.add(name)
            self._press.add(name)
        elif action == glfw.RELEASE:
            self._down.discard(name)

    def _button(self, w, button, action, mods):
        if not self._focused or self._stop or "SPACE" in self._down:
            return
        # Querying the OS here may jump ahead of queued mousemove events.
        if self._last is None:
            self._last = glfw.get_cursor_pos(w)
        if button == glfw.MOUSE_BUTTON_RIGHT:
            self._right = action == glfw.PRESS
            self._left = False
        if button != glfw.MOUSE_BUTTON_LEFT or self.mode != "mouse" or self._right:
            return
        self._left = action == glfw.PRESS
        if self._left and self.task == "walk" and self._projection is not None:
            width, height = glfw.get_window_size(w)
            if width and height:
                x, y = self._last
                self._point = self._projection.ground(x / width, y / height)

    def _move(self, w, x, y):
        prev, self._last = self._last, (x, y)
        if prev is None or not self._focused or not (self._left or self._right):
            return
        width, height = glfw.get_window_size(w)
        if not width or not height:
            return
        du, dv = (x - prev[0]) / width, (y - prev[1]) / height
        if self._right:
            self.camera.azimuth -= 180 * du
            self.camera.elevation = np.clip(self.camera.elevation - 150 * dv, -85, -5)
        elif self.task == "hand" and self._projection is not None:
            self._drag += self._rotation.T @ self._projection.translation(du, dv, self._depth)

    def _scroll(self, w, horizontal, vertical):
        if not self._focused or self._stop or "SPACE" in self._down:
            return
        if self.mode == "mouse" and self.task == "hand":
            if self._projection is not None:
                self._drag += self._rotation.T @ self._projection.translation(0, 0, self._depth, vertical)
        else:
            self.camera.distance = np.clip(self.camera.distance * np.exp(-.1 * vertical), 1., 10.)

    def poll(self):
        glfw.poll_events()
        closed = self._quit or bool(glfw.window_should_close(self.window))
        focused = self._focused and not glfw.get_window_attrib(self.window, glfw.ICONIFIED)
        stop = bool(self._stop or "SPACE" in self._down or not focused or closed)
        if not focused or closed:
            self._reset()
        keys = sorted(self._down | self._press)
        sample = dict(focused=bool(focused), quit=closed, stop=stop, keys=keys,
                      point=None if stop else self._point,
                      drag=[0., 0., 0.] if stop else self._drag.tolist())
        self._point = None
        self._press.clear()
        self._drag.fill(0)
        self._stop = False
        return sample

    def _markers(self, qpos, goal, estimate):
        scene = self.scene
        here = qpos[:2]
        if self.task == "walk":
            # Half-metre ground grid with an emphasized world origin.
            center = np.round(here)
            for i in (0, 1):
                for step in range(-8, 9):
                    p = np.r_[center - 4., .003]
                    p[i] = center[i] + .5 * step
                    end = p.copy()
                    end[1 - i] += 8.
                    tint = (.35, .44, .55, 1.) if p[i] else (.5, .67, .78, 1.)
                    _mark(scene, p, tint, .0028, end)
            target = np.r_[goal, .025]
            if self.mode != "mouse":
                velocity = (goal - here) / .25
                origin = np.r_[here, .025]
                _mark(scene, target, GOLD, .028)
                if np.linalg.norm(velocity) > .01 and scene.ngeom < scene.maxgeom:
                    g = scene.geoms[scene.ngeom]
                    kind = mj.mjtGeom.mjGEOM_ARROW
                    mj.mjv_initGeom(g, kind, np.full(3, .018), origin,
                                    np.eye(3).ravel(), np.asarray(GOLD, np.float32))
                    mj.mjv_connector(g, kind, .018, origin, target)
                    scene.ngeom += 1
                return f"Requested speed   {np.linalg.norm(velocity):.2f} m/s     Arrow   0.25 s"
            _mark(scene, target, GOLD, .057)
            _mark(scene, target, GOLD, .008, target + np.array([0, 0, .32]))
            _mark(scene, np.r_[here, .019], CYAN, .009, target)
            return f"GOAL   {goal[0]:+.2f}  {goal[1]:+.2f} m     Distance   {np.linalg.norm(goal-here):.2f} m"
        rot = self.data.xmat[self.torso].reshape(3, 3)
        self._rotation = rot.copy() if self.frame == "torso" else np.eye(3)
        targets = goal @ rot.T + self.data.xpos[self.torso] if self.frame == "torso" else goal
        self._depth = np.dot(targets.mean(axis=0)-self._projection.origin, self._projection.forward)
        values = []
        for side, site, target in zip(self.sides, self.palms, targets):
            hand = self.data.site_xpos[site]
            _mark(scene, target, GOLD, .026)
            _mark(scene, hand, CYAN, .019)
            _mark(scene, hand, CYAN, .006, target)
            values.append(f"{side.upper()}   {np.linalg.norm(target-hand)*100:.1f} cm")
        return "PALM   " + "     ".join(values)

    def draw(self, qpos, goal, estimate, status):
        w, h = glfw.get_framebuffer_size(self.window)
        if not w or not h:
            self._projection = None
            return
        qpos, goal = np.asarray(qpos), np.asarray(goal)
        self.data.qpos[:] = qpos
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [*qpos[:2], 1.06 if self.task == "hand" else .53]
        mj.mjv_updateScene(self.model, self.data, self.options, None, self.camera,
                           mj.mjtCatBit.mjCAT_ALL, self.scene)
        self._projection = Projection(mj.mjv_averageCamera(*self.scene.camera), w / h)
        detail = self._markers(qpos, goal, estimate)
        _mark(self.scene, np.r_[qpos[:2], .033], CYAN, .033)
        if estimate is None:
            tracking = "Estimate unavailable"
        else:
            _mark(self.scene, np.r_[estimate[:2], .082], VIOLET, .026)
            error = 100 * np.linalg.norm(qpos[:2] - estimate[:2])
            tracking = f"Estimate   {estimate[0]:+.2f}  {estimate[1]:+.2f} m     Drift   {error:.1f} cm"
        projection = mj.MjrRect(0, 0, w, h)
        mj.mjr_render(projection, self.scene, self.context)
        heading = f"UFO    /    {self.task.upper()}    /    {self.mode.upper()}      {status}"
        body = f"Base   {qpos[0]:+.2f}  {qpos[1]:+.2f} m     {tracking}"
        if self.task == "hand":
            help_text = "WASD move    Q/E down/up    1/2/3 left/right/both    R reset"
            if self.mode == "mouse":
                help_text += "\nDrag to move    Wheel for depth"
        else:
            help_text = {"mouse": "Click the ground to set or replace a goal    Wheel zoom",
                         "keyboard": "W/S forward/back    A/D left/right    Q/E turn left/right",
                         "joystick": "Left stick move    Right stick turn    RB fast    B brake"}[self.mode]
        for y, text, color in ((h-100, heading+"\n"+detail+"\n"+body, GOLD),
                               (0, help_text+"\nRight drag orbit    Space stop    Esc exit", CYAN)):
            panel = mj.MjrRect(0, max(0, y), w, 100)
            mj.mjr_rectangle(panel, .025, .05, .10, .82)
            mj.mjr_rectangle(mj.MjrRect(0, panel.bottom, 4, 100), *color)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_LEFT, panel,
                           text, "", self.context)
        glfw.swap_buffers(self.window)

    def close(self):
        if self.context is not None:
            self.context.free()
            self.context = None
        if self.window:
            glfw.destroy_window(self.window)
            self.window = None
        if self._active:
            glfw.terminate()
            self._active = False
