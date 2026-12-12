"""Raw Decoder visualization is independent of policy and recording dynamics."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import time

import numpy as np
import pytest

from robojudo.video.reference_display import ReferencePublisher, ReferenceScene, reference_label
from robojudo.video.sim_recording import WIDTH, HEIGHT, compose
from robojudo.video.vision_worker import Sample, _load_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def adapter():
    package = ROOT / ".local/rgb_bfm/original_pipeline"
    if not package.exists():
        pytest.skip("Install original teacher package")
    _load_bundle(package)
    from lib.util.ufo_bfm import source_adapter
    return source_adapter()


def test_raw_pose_uses_decoder_joint_names_and_absolute_wxyz_root(adapter):
    scene = ReferenceScene(adapter.source_xml, adapter.model_joint_names)
    try:
        q = np.array([np.cos(.3), 0, 0, np.sin(.3)])
        d = np.arange(29) * .01 - .1
        p = np.array([.2, -.4, .72])
        msg = dict(xml=str(adapter.source_xml), joint_names=adapter.model_joint_names,
                   root_position=p, root_quaternion=q, dof=d)
        scene.apply(msg)
        for name, value in zip(adapter.model_joint_names, d):
            assert scene.data.qpos[scene.model.joint(name).qposadr[0]] == pytest.approx(value)
        np.testing.assert_allclose(scene.data.body("pelvis").xpos, p)
        np.testing.assert_allclose(scene.data.body("pelvis").xquat, q)
        assert np.all(scene.data.qvel == 0) and scene.data.time == 0  # no mj_step
        assert scene.renderer is None  # pose mapping does not create GL in inference
        with pytest.raises(ValueError, match="Invalid"):
            scene.apply({**msg, "root_quaternion": [2, 0, 0, 0]})
    finally:
        scene.close()


def test_publisher_keeps_raw_pose_and_capture_age_through_hold_loss_and_eof(monkeypatch, adapter):
    packets = []
    class Sender:
        def __init__(self, endpoint): self.endpoint = endpoint
        def send(self, kind, stamp, payload): packets.append((self.endpoint, kind, json.loads(payload)))
        def close(self): pass
    monkeypatch.setattr("robojudo.video.reference_display._Sender", Sender)
    publisher = ReferencePublisher("window", adapter, "recorder")
    state = dict(root_position=np.array([1., 2., .8]), root_quaternion=np.array([1., 0, 0, 0]), dof=np.arange(29)*.01)
    s = Sample(12, 10, .4, 100., None)
    publisher.publish(s, state, 5)
    held = Sample(13, 10, 13/30, 100., None, held=True)
    publisher.publish(held, state, 5)
    publisher.publish(Sample(23, 23, 23/30, 101., None), None, 6)
    publisher.publish(s, None, 6, eof=True)
    window = [msg for endpoint, _, msg in packets if endpoint == "window"]
    recorder = [msg for endpoint, _, msg in packets if endpoint == "recorder"]
    assert window == recorder
    assert [msg["status"] for msg in window] == ["fresh", "held", "lost", "ended"]
    for msg in window:
        assert msg["captured_at"] == 100 and msg["source_frame_id"] == 10
        np.testing.assert_array_equal(msg["dof"], state["dof"])
        np.testing.assert_array_equal(msg["root_position"], state["root_position"])
    assert "STALE" in reference_label(window[0], window[0]["produced_at"] + .6)
    assert "LOST" in reference_label(window[2], window[2]["produced_at"] + 1)


def test_record_comparison_rgb_top_reference_left_actual_right():
    rgb = np.full((540, 960, 3), [255, 0, 0], np.uint8)
    ref = np.full((540, 480, 3), [0, 255, 0], np.uint8)
    actual = np.full((540, 480, 3), [0, 0, 255], np.uint8)
    result = compose(rgb, actual, 3, .04, .01, "TRACKING", reference=ref, reference_text="DECODER REF")
    assert result.shape == (1080, 960, 3)
    np.testing.assert_array_equal(result[270, 480], [255, 0, 0])
    np.testing.assert_array_equal(result[810, 240], [0, 255, 0])
    np.testing.assert_array_equal(result[810, 720], [0, 0, 255])


@pytest.mark.parametrize("real", [False, True])
def test_display_ref_launcher_routes_only_to_vision(monkeypatch, tmp_path, real):
    import sys
    from robojudo.deploy import camera, workstation
    cli = workstation if real else camera
    commands = []
    if not real:
        monkeypatch.setattr('robojudo.video.sim_recording.RecordingSession',
                            lambda *a, **kw: SimpleNamespace(environment={}, check=lambda: None, close=lambda: None))
    def spawn(command, **kw):
        commands.append(command)
        if "--ready-file" in command:
            Path(command[command.index("--ready-file")+1]).touch()
        if "--latent-socket" in command:
            Path(command[command.index("--latent-socket")+1]).touch()
        return SimpleNamespace(poll=lambda: 0, returncode=0)
    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    monkeypatch.setattr(cli, "stop" if real else "_stop", lambda *_: None)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    monkeypatch.setenv("DISPLAY", ":test")
    monkeypatch.setattr(sys, "argv", ["test", "--policy-version", "c-full4", "--variant", "teacher",
                                     "--display_ref", "--no-preview", "--output", str(tmp_path),
                                     *(["--net-if", "lo"] if real else [])])
    cli.main()
    assert "--display_ref" in commands[0] and "--display_ref" not in commands[1]


def test_display_ref_rejects_non_teacher_before_launch(monkeypatch):
    import sys
    from robojudo.deploy import camera
    spawn = Mock(side_effect=AssertionError("must not launch"))
    monkeypatch.setattr(camera.subprocess, "Popen", spawn)
    monkeypatch.setattr(sys, "argv", ["test", "--variant", "tcn-gru", "--display_ref"])
    with pytest.raises(SystemExit): camera.main()
    spawn.assert_not_called()


def test_worker_publishes_same_frame_decoder_pose_without_changing_reference():
    from test_ufo_teacher import bare_worker
    from robojudo.video.teacher import FastTeacherVisionWorker
    from robojudo.video.vision_source import Frame
    worker = bare_worker(FastTeacherVisionWorker)
    worker.head.last_state = dict(dof=np.arange(29))
    worker.reference_publisher = Mock()
    batches = list(worker.process([Frame(0, None, 50., 0.)], finalize=False))
    args = worker.reference_publisher.publish.call_args.args
    assert args[0] is batches[0][-1][0] and args[1] is worker.head.last_state
    np.testing.assert_array_equal(batches[0][-1][1], np.r_[16., np.zeros(255)])


def test_record_five_panels_preserve_order():
    colors = [[240,0,0], [0,240,0], [0,0,240], [240,240,0], [0,240,240]]
    rgb, ref, actual, ref_fixed, sim_fixed = [np.full((540,480,3), c, np.uint8) for c in colors]
    result = compose(rgb, actual, 0, 0, 0, 'test', reference=ref,
                     reference_fixed=ref_fixed, simulation_fixed=sim_fixed)
    assert result.shape == (1620,960,3)
    for (y,x), c in zip([(270,480),(810,240),(810,720),(1350,240),(1350,720)], colors):
        np.testing.assert_array_equal(result[y,x], c)


def test_heading_alignment_removes_initial_quarter_turn_preserves_motion_and_raw_data():
    from scipy.spatial.transform import Rotation
    from robojudo.video.recording_views import HeadingAlignment, yaw_wxyz
    quat = lambda yaw: Rotation.from_euler('ZYX', [yaw,.15,-.2]).as_quat(scalar_first=True)
    initial = dict(root_position=[3.,4.,.8], root_quaternion=quat(np.pi/2).tolist(),
                   dof=[.1]*29, source_frame_id=12, session_id=1)
    before = json.dumps(initial)
    align = HeadingAlignment(initial, [1.,2.,.9], [1.,0.,0.,0.])
    aligned = align.apply(initial)
    assert yaw_wxyz(aligned['root_quaternion']) == pytest.approx(0, abs=1e-7)
    np.testing.assert_allclose(aligned['root_position'], [1,2,.8])
    np.testing.assert_allclose(Rotation.from_quat(aligned['root_quaternion'], scalar_first=True).as_euler('ZYX'),
                               [0,.15,-.2], atol=1e-7)
    later = {**initial, 'root_position': [3.,5.,.85], 'root_quaternion': quat(np.pi/2+.3), 'session_id':2}
    result = align.apply(later)
    np.testing.assert_allclose(result['root_position'], [2,2,.85])
    assert yaw_wxyz(result['root_quaternion']) == pytest.approx(.3)
    assert result['dof'] == initial['dof']
    assert json.dumps(initial) == before  # no modification to B/control/reference log


def test_fixed_lens_expands_without_camera_repositioning(adapter):
    import mujoco
    from robojudo.video.recording_views import ComparisonViews
    scene = ReferenceScene(adapter.source_xml, adapter.model_joint_names, grid=False)
    view = ComparisonViews(scene.model, SimpleNamespace(width=480,height=540), [0,0,.8], 0)
    msg = dict(xml=str(adapter.source_xml), joint_names=adapter.model_joint_names,
               root_position=[0,0,.8],root_quaternion=[1,0,0,0],dof=np.zeros(29))
    scene.apply(msg)
    original = (view.fixed.lookat.copy(),view.fixed.distance,view.fixed.azimuth,view.fixed.elevation)
    assert view.required_fov(scene.data) == 45
    scene.apply({**msg, 'root_position': [8,-5,.8]})
    fov = view.required_fov(scene.data)
    assert 90 < fov < 175
    # Conservative projected geometry bounds fit the narrower (horizontal) FOV.
    ids = view.robot_geoms
    rad = scene.model.geom_rbound[ids]
    depth = view.fixed_height - scene.data.geom_xpos[ids,2] - rad
    extent = np.linalg.norm(scene.data.geom_xpos[ids,:2], axis=1) + rad
    assert np.all(extent / depth < np.tan(np.deg2rad(fov/2)) * (480/540))
    np.testing.assert_array_equal(original[0],view.fixed.lookat)
    assert original[1:] == (view.fixed.distance,view.fixed.azimuth,view.fixed.elevation)
    assert not any((mujoco.mj_id2name(scene.model,mujoco.mjtObj.mjOBJ_GEOM,i) or '').startswith('decoder_grid')
                   for i in range(scene.model.ngeom))
    scene.close()
