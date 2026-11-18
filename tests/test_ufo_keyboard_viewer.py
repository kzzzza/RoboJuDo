"""Real MuJoCo callbacks and 50Hz key sampling regressions; no display/robot."""

from types import SimpleNamespace

import glfw
import mujoco
import pytest

from robojudo.environment.utils.mujoco_viewer_compat import MujocoViewer
from robojudo.pipeline.ufo_amo_pipeline import UfoAmoPipeline


def keys(pipeline, events):
    return pipeline._controls({"KeyboardCtrl": {"keyboard_event": events}})[0]


@pytest.fixture
def pipeline():
    p = UfoAmoPipeline.__new__(UfoAmoPipeline)
    p._real_mode = False
    p._keys = set()
    p.cfg = SimpleNamespace(stick_deadzone=0.1)
    return p


@pytest.mark.parametrize("key,button", [("a", "A"), ("Y", "Y"), ("b", "B"), ("x", "X"), ("Key.space", "R2")])
def test_press_release_between_polls_delivered_once(pipeline, key, button):
    tap = [dict(name=key, pressed=True), dict(name=key, pressed=False)]
    assert keys(pipeline, tap)[button]
    assert not keys(pipeline, [])[button]
    assert not pipeline._keys


def test_held_key_and_repeat_do_not_queue_new_press(pipeline):
    assert keys(pipeline, [dict(name="y", pressed=True)])["Y"]
    assert keys(pipeline, [])["Y"]
    assert not keys(pipeline, [dict(name="y", pressed=True), dict(name="y", pressed=False)])["Y"]
    assert not keys(pipeline, [])["Y"]


def test_overlay_distinguishes_next_button_from_locked_fault(pipeline):
    view = SimpleNamespace()
    pipeline.env = SimpleNamespace(viewer=view)
    pipeline.real_state = "PREPARED"
    pipeline._fault_stop = False
    pipeline._viewer_status()
    assert view.control_status == ("PREPARED", "Y: active AMO balance")
    pipeline.real_state = "STOPPED"
    pipeline._fault_stop = True
    pipeline._viewer_status()
    assert "FAULT LOCKED" in view.control_status[1]


@pytest.fixture
def viewer(monkeypatch):
    # Exercise actual current pybind signatures, without an OpenGL window.
    from mujoco_viewer.callbacks import Callbacks

    v = MujocoViewer.__new__(MujocoViewer)
    Callbacks.__init__(v, hide_menus=True)
    v.model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body pos="0 0 .6"><freejoint/><geom type="sphere" size=".2"/></body></worldbody></mujoco>'
    )
    v.data = mujoco.MjData(v.model)
    mujoco.mj_forward(v.model, v.data)
    v.cam = mujoco.MjvCamera()
    v.cam.lookat[:] = [0, 0, 0.6]
    v.cam.distance = 3
    v.cam.azimuth = 90
    v.cam.elevation = -20
    v.scn = mujoco.MjvScene(v.model, maxgeom=100)
    v.pert = mujoco.MjvPerturb()
    v.vopt = mujoco.MjvOption()
    v.viewport = mujoco.MjrRect(0, 0, 640, 480)
    v._scale = 1
    mujoco.mjv_updateScene(v.model, v.data, v.vopt, v.pert, v.cam, mujoco.mjtCatBit.mjCAT_ALL, v.scn)
    monkeypatch.setattr(glfw, "get_key", lambda *a: glfw.RELEASE)
    monkeypatch.setattr(glfw, "get_framebuffer_size", lambda *a: (640, 480))
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda *a: (320, 240))
    return v


def test_rotate_and_zoom_use_scene_argument(viewer):
    v = viewer
    v._button_left_pressed = True
    before = (v.cam.azimuth, v.cam.elevation)
    v._cursor_pos_callback(None, 10, 20)
    assert (v.cam.azimuth, v.cam.elevation) != before
    distance = v.cam.distance
    v._scroll_callback(None, 0, 1)
    assert v.cam.distance != distance


def test_double_click_select_uses_scalar_skin_id(viewer, monkeypatch):
    clock = iter([1.0, 1.05, 1.1])
    monkeypatch.setattr(glfw, "get_time", lambda: next(clock))
    viewer._mouse_button_callback(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    viewer._mouse_button_callback(None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, 0)
    viewer._mouse_button_callback(None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    assert viewer.pert.select == 1
    assert viewer.pert.skinselect == -1
