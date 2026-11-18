"""Project-owned mouse callbacks for the installed MuJoCo Python bindings.

Keep the vendor submodule unchanged: its 3.x camera call omits MjvScene and
its selection callback assigns an ndarray to the scalar skinselect property.
"""

import glfw
import mujoco
import numpy as np
from mujoco_viewer import MujocoViewer as VendorViewer


class MujocoViewer(VendorViewer):
    def _cursor_pos_callback(self, window, xpos, ypos):
        if not (self._button_left_pressed or self._button_right_pressed):
            return
        shift = any(glfw.get_key(window, key) == glfw.PRESS for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT))
        if self._button_right_pressed:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        dx = int(self._scale * xpos) - self._last_mouse_x
        dy = int(self._scale * ypos) - self._last_mouse_y
        _, height = glfw.get_framebuffer_size(window)
        if height <= 0:
            return
        with self._gui_lock:
            if self.pert.active:
                mujoco.mjv_movePerturb(self.model, self.data, action, dx / height, dy / height, self.scn, self.pert)
            else:
                mujoco.mjv_moveCamera(self.model, action, dx / height, dy / height, self.scn, self.cam)
        self._last_mouse_x = int(self._scale * xpos)
        self._last_mouse_y = int(self._scale * ypos)

    def _scroll_callback(self, window, x_offset, y_offset):
        with self._gui_lock:
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * y_offset, self.scn, self.cam)

    def _mouse_button_callback(self, window, button, act, mods):
        self._button_left_pressed = button == glfw.MOUSE_BUTTON_LEFT and act == glfw.PRESS
        self._button_right_pressed = button == glfw.MOUSE_BUTTON_RIGHT and act == glfw.PRESS
        x, y = glfw.get_cursor_pos(window)
        self._last_mouse_x, self._last_mouse_y = int(self._scale * x), int(self._scale * y)
        now = glfw.get_time()
        left_double = (
            self._button_left_pressed
            and self._last_left_click_time is not None
            and 0.01 < now - self._last_left_click_time < 0.3
        )
        right_double = (
            self._button_right_pressed
            and self._last_right_click_time is not None
            and 0.01 < now - self._last_right_click_time < 0.2
        )
        if self._button_left_pressed:
            self._last_left_click_time = now
        if self._button_right_pressed:
            self._last_right_click_time = now
        self._left_double_click_pressed, self._right_double_click_pressed = left_double, right_double
        control = bool(mods & glfw.MOD_CONTROL)
        perturb = 0
        if control and self.pert.select > 0:
            if self._button_right_pressed:
                perturb = mujoco.mjtPertBit.mjPERT_TRANSLATE
            elif self._button_left_pressed:
                perturb = mujoco.mjtPertBit.mjPERT_ROTATE
            if perturb and not self.pert.active:
                mujoco.mjv_initPerturb(self.model, self.data, self.scn, self.pert)
        self.pert.active = int(perturb)
        if left_double or right_double:
            width, height = self.viewport.width, self.viewport.height
            if width <= 0 or height <= 0:
                return
            point = np.zeros((3, 1), np.float64)
            geom, flex, skin = (np.zeros((1, 1), np.int32) for _ in range(3))
            arguments = [
                self.model,
                self.data,
                self.vopt,
                width / height,
                self._scale * x / width,
                1 - self._scale * y / height,
                self.scn,
                point,
                geom,
            ]
            if tuple(map(int, mujoco.__version__.split(".")[:2])) >= (3, 0):
                arguments.append(flex)
            body = mujoco.mjv_select(*arguments, skin)
            if right_double:
                if body >= 0:
                    self.cam.lookat = point.ravel()
                if control and body > 0:
                    self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    self.cam.trackbodyid, self.cam.fixedcamid = body, -1
            elif body >= 0:
                self.pert.select, self.pert.skinselect = int(body), int(skin.item())
                rotation = self.data.xmat[body].reshape(3, 3)
                self.pert.localpos = rotation.T @ (point.ravel() - self.data.xpos[body])
            else:
                self.pert.select, self.pert.skinselect = 0, -1
            self.pert.active = 0
        if act == glfw.RELEASE:
            self.pert.active = 0

    def _create_overlay(self):
        super()._create_overlay()
        status = getattr(self, "control_status", None)
        if status is not None:
            self._overlay[mujoco.mjtGridPos.mjGRID_TOPRIGHT] = ["Control\nNext\n", f"{status[0]}\n{status[1]}\n"]
