"""Recording path/layout, independent state snapshots and launcher wiring."""

import json
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from robojudo.video.sim_recording import (
    HEIGHT,
    SOCKET_ENV,
    WIDTH,
    SimulationPublisher,
    _Sender,
    compose,
    create_directory,
)


def test_recording_directories_partition_models_and_do_not_overwrite(tmp_path):
    date = datetime(2026, 11, 24, 12, 22)
    first = create_directory("c-full4", "tcn-gru", tmp_path, date)
    second = create_directory("c-full4", "tcn-gru", tmp_path, date)
    third = create_directory("m0", "tcn", tmp_path, date)
    assert first == tmp_path / "c_full_tcn_gru/2026_1124_1222"
    assert second == tmp_path / "c_full_tcn_gru/2026_1124_1222_01"
    assert third.parent.name == "m0_tcn"
    with pytest.raises(KeyError):
        create_directory("../bad", "tcn", tmp_path, date)


def test_composition_top_rgb_bottom_simulation_and_preserved_aspect_ratio():
    camera = np.zeros((100, 100, 3), dtype=np.uint8)
    camera[:, :, 0] = 255
    simulation = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    simulation[:, :, 2] = 255
    picture = compose(camera, simulation, 1.0, 0.02, 0.01, "m0")
    assert picture.shape == (2 * HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(picture[HEIGHT // 2, WIDTH // 2], [255, 0, 0])
    np.testing.assert_array_equal(picture[HEIGHT + HEIGHT // 2, WIDTH // 2], [0, 0, 255])
    np.testing.assert_array_equal(picture[HEIGHT // 2, 10], [0, 0, 0])


def test_absent_record_flag_does_not_construct_or_touch_environment(monkeypatch):
    monkeypatch.delenv(SOCKET_ENV, raising=False)
    assert SimulationPublisher.from_environment(object()) is None


def test_snapshot_releases_physics_lock_before_transport(monkeypatch, tmp_path):
    # Replace transport construction only; use real MuJoCo get/setState.
    monkeypatch.setattr(_Sender, "__init__", lambda self, *_: setattr(self, "next_frame_at", 0.0))
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    data.qpos[0] = 0.123
    lock = threading.Lock()
    env = SimpleNamespace(
        model=model,
        data=data,
        _physics_lock=lock,
        viewer=None,
        cfg_env=SimpleNamespace(is_sim=True, xml=str(tmp_path / "scene.xml"), scene_style="model"),
    )
    publisher = SimulationPublisher("unused", env)
    received = []

    def send(kind, timestamp, payload):
        acquired = []

        def physics():
            with lock:
                acquired.append(True)

        thread = threading.Thread(target=physics)
        thread.start()
        thread.join(0.5)
        assert acquired, "IPC held the sensor physics lock"
        received.append(json.loads(payload))

    publisher.send = send
    publisher.publish("TRACKING")
    copied = mujoco.MjData(model)
    mujoco.mj_setState(model, copied, np.asarray(received[0]["state"]), publisher.spec)
    assert copied.qpos[0] == pytest.approx(0.123)
    assert received[0]["mode"] == "TRACKING"


def test_backpressure_is_dropped_instead_of_raising():
    sender = object.__new__(_Sender)
    sender.socket = Mock(sendto=Mock(side_effect=BlockingIOError()))
    sender.endpoint, sender.sent, sender.dropped = "unused", 0, 0
    before = time.monotonic()
    sender.send(b"S", before, b"{}")
    assert time.monotonic() - before < 0.1
    assert (sender.sent, sender.dropped) == (0, 1)


@pytest.mark.parametrize("display_ref", [False, True])
def test_camera_launcher_passes_recording_only_to_children(monkeypatch, tmp_path, display_ref):
    import sys
    from pathlib import Path

    import robojudo.video.sim_recording as recording
    from robojudo.deploy import camera

    commands = []
    session = SimpleNamespace(environment={SOCKET_ENV: "test-recording.sock"}, check=Mock(), close=Mock())
    created = []

    def start_recording(*args, **kwargs):
        created.append((args, kwargs))
        return session

    def spawn(command, **kwargs):
        commands.append((command, kwargs["env"]))
        if "--latent-socket" in command:
            Path(command[command.index("--latent-socket") + 1]).touch()
            return SimpleNamespace(poll=lambda: None, returncode=0)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(recording, "RecordingSession", start_recording)
    monkeypatch.setattr(camera.subprocess, "Popen", spawn)
    monkeypatch.setattr(camera, "_stop", lambda _: None)
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.setattr(sys, "argv", ["camera", "--record", "--no-preview", "--output", str(tmp_path),
                                     *(["--variant", "teacher", "--display_ref"] if display_ref else [])])
    camera.main()
    assert created[0][0] == ("m0", "teacher" if display_ref else "tcn")
    assert created[0][1]["with_reference"] is display_ref
    assert len(commands) == 2
    assert all(env[SOCKET_ENV] == "test-recording.sock" for _, env in commands)
    session.close.assert_called_once()
