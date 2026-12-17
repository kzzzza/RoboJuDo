"""Private GLFW input process for EditInput. No DDS, model or motor access."""

import json
import os
import socket
import sys
import time

# Apply before the graphics stack spawns driver and worker threads. With an
# empty set, inherit the caller's CPU affinity (including single-CPU servers).
if __name__ == "__main__" and sys.argv[5:]:
    os.sched_setaffinity(0, set(map(int, sys.argv[5:])))

import glfw as g
import mujoco as mj


_KEYS = {getattr(g, "KEY_" + name): name for name in (
    *"ABXYJL12IKUOWS", "UP", "RIGHT", "DOWN", "LEFT")}
_KEYS.update({g.KEY_LEFT_BRACKET: "[", g.KEY_RIGHT_BRACKET: "]",
              g.KEY_BACKSPACE: "Reset", g.KEY_SPACE: "R2"})


def gamepad(state):
    a, b = state.axes, state.buttons
    keys = {s for s in "AXYB" if b[getattr(g, "GAMEPAD_BUTTON_" + s)]}
    for label, index in (("L1", g.GAMEPAD_BUTTON_LEFT_BUMPER), ("R1", g.GAMEPAD_BUTTON_RIGHT_BUMPER),
                         ("Up", g.GAMEPAD_BUTTON_DPAD_UP), ("Down", g.GAMEPAD_BUTTON_DPAD_DOWN),
                         ("Reset", g.GAMEPAD_BUTTON_DPAD_LEFT)):
        if b[index]:
            keys.add(label)
    if not all(abs(v) <= 1.05 for v in a):
        raise ValueError("invalid gamepad axis")
    if a[g.GAMEPAD_AXIS_RIGHT_TRIGGER] > .2:
        keys.add("R2")
    return keys, (a[g.GAMEPAD_AXIS_LEFT_X], -a[g.GAMEPAD_AXIS_LEFT_Y],
                  a[g.GAMEPAD_AXIS_RIGHT_X], -a[g.GAMEPAD_AXIS_RIGHT_Y])


class Controls:
    def __init__(self, window, source, mouse):
        self.window, self.source, self.mouse = window, source, mouse
        self.down, self.taps, self.anchor = set(), set(), {}
        self.focused = bool(g.get_window_attrib(window, g.FOCUSED))
        self.blur, self.disconnected = False, False
        self.device = None
        if source == "joystick":
            self.device = next((i for i in range(g.JOYSTICK_1, g.JOYSTICK_LAST+1)
                                if g.joystick_present(i) and g.joystick_is_gamepad(i)), None)
            if self.device is None:
                raise RuntimeError("Connect a standard GLFW gamepad before launch")
            g.set_joystick_callback(self.connection)
        g.set_key_callback(window, self.key)
        g.set_window_focus_callback(window, self.focus)
        if mouse:
            g.set_mouse_button_callback(window, self.button)
            g.set_scroll_callback(window, self.scroll)

    def connection(self, device, event):
        if device == self.device and event == g.DISCONNECTED:
            self.disconnected = True

    def focus(self, window, active):
        self.focused = bool(active)
        if not active:
            self.blur = True
            self.anchor.clear()
            self.down.clear()
            self.taps.intersection_update({"R2"})

    def key(self, window, key, scan, action, mods):
        if key == g.KEY_ESCAPE and action == g.PRESS:
            g.set_window_should_close(window, True)
        name = _KEYS.get(key)
        if name and action == g.PRESS and self.focused:
            self.down.add(name)
            if name in ("A", "B", "X", "Y", "R2", "[", "]", "Reset"):
                self.taps.add(name)
        if action == g.RELEASE:
            self.down.discard(name)

    def button(self, window, button, action, mods):
        if button not in (g.MOUSE_BUTTON_LEFT, g.MOUSE_BUTTON_RIGHT):
            return
        if action == g.PRESS and self.focused:
            self.anchor[button] = [*g.get_cursor_pos(window), 0.]
        else:
            self.anchor.pop(button, None)

    def scroll(self, window, dx, dy):
        for p in self.anchor.values():
            p[2] = max(-.10, min(.10, p[2] + .01*dy))

    def frame(self):
        keys = self.down | self.taps
        self.taps.clear()
        axes = (0., 0., 0., 0.)
        hands = [[0., 0., 0.] for _ in range(2)]
        if self.device is not None:
            state = g.get_gamepad_state(self.device)
            if self.disconnected or state is None:
                raise RuntimeError("USB controller disconnected")
            buttons, axes = gamepad(state)
            keys = buttons | keys.intersection({"R2", "Reset"})
        elif self.source == "keyboard":
            axes = (("RIGHT" in keys) - ("LEFT" in keys), ("UP" in keys) - ("DOWN" in keys),
                    ("L" in keys) - ("J" in keys), 0.)
            for i in range(2):
                if str(i+1) in keys:
                    hands[i] = [.10 * ((pos in keys) - (neg in keys))
                                for pos, neg in ("IK", "UO", "WS")]
        else:
            keys &= {"R2", "Reset"}
        for i, (x, y, depth) in self.anchor.items():
            px, py = g.get_cursor_pos(self.window)
            hands[i] = [depth, .001*(x-px), .001*(y-py)]
            keys.add("Drag")
        frame = dict(time=time.monotonic(), focused=self.focused and not self.blur,
                     keys=sorted(keys), axes=axes, hands=hands)
        self.blur = False
        return frame


def draw(window, context, controls, frame):
    w, h = g.get_framebuffer_size(window)
    if not w or not h:
        return
    label = "INPUT" if frame["focused"] else "UNFOCUSED   /   release controls"
    axes = "  ".join(f"{v:+.2f}" for v in frame["axes"])
    help_text = {
        "keyboard": "Arrows  move      J / L  turn      [ / ]  video yaw\n"
                    "Hold 1 / 2 + I K    depth     U O    side     W S    height",
        "joystick": "Left stick  move      Right stick  turn / trim\n"
                    "LB / RB + right stick  palms      D-pad up / down  depth",
        "unitree": "G1 left stick  move      Right stick  turn / trim\n"
                   "L1 / R1 + right stick  palms      D-pad up / down  depth",
    }[controls.source]
    if controls.mouse:
        help_text += "\nDrag left / right mouse  palms      Wheel  depth"
    header = f"UFO    /    {controls.source.upper()}    /    {label}"
    detail = f"Axes    {axes}      {' '.join(frame['keys'])}"
    for y, height, text, color in (
        (h-78, 78, header+"\n"+detail, (.05, .18, .22)),
        (48, h-126, help_text, (.045, .08, .14)),
        (0, 48, "STOP    Space / R2       Esc  close", (.35, .085, .075)),
    ):
        panel = mj.MjrRect(0, max(0, y), w, max(1, height))
        mj.mjr_rectangle(panel, *color, 1.)
        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_LEFT, panel, text, "", context)
    g.swap_buffers(window)


def run(sock, source, mouse, preflight=False):
    if not g.init():
        raise RuntimeError("Desktop unavailable. Use unitree without mouse for headless G1.")
    window = context = None
    try:
        g.window_hint(g.RESIZABLE, g.FALSE)
        window = g.create_window(680, 252, "UFO edit controls", None, None)
        if not window:
            raise RuntimeError("Could not open UFO edit controls")
        g.make_context_current(window)
        g.swap_interval(0)
        context = mj.MjrContext(mj.MjModel.from_xml_string("<mujoco/>"), mj.mjtFontScale.mjFONTSCALE_150)
        controls = Controls(window, source, mouse)
        if preflight:
            g.poll_events()
            if g.window_should_close(window):
                raise RuntimeError("Input window closed during startup")
            draw(window, context, controls, controls.frame())
            sock.send(b"ready")
        sock.setblocking(False)
        started = False
        last_render = 0.
        while not g.window_should_close(window) and os.getppid() != 1:
            g.poll_events()
            if not started:
                try:
                    started = sock.recv(16) == b"start"
                except BlockingIOError:
                    pass
            frame = controls.frame()
            if started:
                sock.send(json.dumps(frame, allow_nan=False).encode())
            if frame["time"] - last_render >= .04:
                draw(window, context, controls, frame)
                last_render = frame["time"]
            time.sleep(.010)
    finally:
        if context is not None:
            context.free()
        if window:
            g.destroy_window(window)
        g.terminate()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        run(channel, sys.argv[2], bool(int(sys.argv[3])), bool(int(sys.argv[4])))
