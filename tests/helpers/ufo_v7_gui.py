"""Actual GLFW display/keyboard-queue regression, restricted to MuJoCo only."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from robojudo.config.config_manager import ConfigManager  # noqa: E402
from robojudo.pipeline.ufo_v7_pipeline import UfoV7Pipeline  # noqa: E402


def main():
    cfg = ConfigManager("g1_ufo_video_camera_v7").get_cfg()
    cfg.ctrl[-1].socket_path = str(ROOT / ".local/ufo_v7/gui-check.sock")
    assert cfg.env.is_sim and cfg.env.env_type == "V7MujocoEnv"
    pipeline = UfoV7Pipeline(cfg)
    durations = []
    keyboard = pipeline.ctrl_manager.controllers["KeyboardCtrl"].inst

    def cycle(key=None):
        if key is not None:
            for pressed in (True, False):
                keyboard.event_queue.put(dict(type="keyboard", name=key, pressed=pressed, timestamp=time.time()))
        began = time.monotonic()
        pipeline.step()
        durations.append(time.monotonic() - began)
        assert not pipeline._fault_stop, pipeline.stop_reason
        time.sleep(max(0.0, 0.02 - (time.monotonic() - began)))

    def wait(state):
        until = time.monotonic() + 5
        while pipeline.real_state != state:
            assert time.monotonic() < until, (state, pipeline.real_state)
            cycle()

    try:
        for _ in range(10):
            cycle()
        viewer = pipeline.env.viewer
        assert viewer.control_status[0] == "DISARMED"
        viewer._scroll_callback(viewer.window, 0, 1)
        viewer._button_left_pressed = True
        viewer._cursor_pos_callback(viewer.window, 10, 10)
        viewer._button_left_pressed = False
        cycle("a")
        wait("PREPARED")
        cycle("y")
        wait("AMO")
        for _ in range(50):
            cycle()
        cycle("Key.space")
        assert pipeline.real_state == "STOPPED" and not pipeline._fault_stop
        cycle()
        cycle("a")
        wait("PREPARED")
        report = dict(
            passed=True,
            robot_connected=False,
            state=pipeline.real_state,
            commands=pipeline.counts["commands_sent"],
            cycles=pipeline.counts["cycles"],
            compute_max_s=max(durations),
            events=list(pipeline.events),
        )
        (ROOT / ".local/ufo_v7/gui-check.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    finally:
        pipeline.safe_stop()
        pipeline.ctrl_manager.shutdown()
        pipeline.env.shutdown()


if __name__ == "__main__":
    main()
