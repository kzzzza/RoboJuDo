"""Paced sensor MuJoCo test. No DDS, G1, GUI or camera. Use a local RZ04 socket."""
import argparse
import json
import os
from pathlib import Path
import socket
import tempfile
import time

import mujoco
import numpy as np

from robojudo.config.config_manager import ConfigManager
from robojudo.pipeline import pipeline_registry
from robojudo.tasks.video_edit import _neutral
from robojudo.video.latent_packet import encode_packet
from robojudo.video.visual_reset import ENV, VisualResetServer


class Teacher:
    session_id = 1

    def reset_for_calibration(self):
        self.session_id += 1


def check(args, directory):
    endpoint = str(directory / "z")
    os.environ[ENV] = endpoint + ".reset"
    server = VisualResetServer(os.environ[ENV])
    camera = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    teacher = Teacher()
    cfg = ConfigManager("g1_ufo_video_camera_unified").get_cfg()
    cfg.ctrl[0].socket_path = endpoint
    cfg.env.render = False
    if args.xml:
        cfg.env.xml = args.xml
    if args.assets:
        cfg.policy.model_dir = str(args.assets / "ufo_c_full4")
        cfg.policy.policy_path = str(args.assets / "ufo_c_full4/best.pt")
        cfg.backward_path = str(args.assets / "backward_encoder.onnx")
    # Reproduce the real launcher. RZ04 is always emitted in the original Teacher's space.
    from types import SimpleNamespace
    from robojudo.deploy.models import configure_policy_options
    from robojudo.policy.ufo_task_policy import _session, NEW_ACTOR, NEW_B, NEW_C
    from robojudo.video.c_full4_assets import BACKWARD_SHA
    from robojudo.tasks.video_edit import BACKWARD
    teacher_b = _session(Path(cfg.backward_path or BACKWARD), BACKWARD_SHA, {"state": 64, "privileged_state": 463},
                         {"z": 256}, False)
    configure_policy_options(cfg, SimpleNamespace(
        ufo_model=args.model, new_assets=args.new_assets, policy_path=None, latent_variant="teacher",
        backward_path=cfg.backward_path if args.model == "stable" else None, control_input=None,
        mouse_hands=False, h_release=args.h_release, mt_release=args.mt_release,
    ))
    cfg.control_input = "unitree"  # simulated UnitreeCtrl, no G1 or DDS
    feedback = bool(cfg.h_release or cfg.mt_release)
    p = pipeline_registry.get(cfg.pipeline_type)(cfg)
    actor = p.policy.policy.actor
    assert not hasattr(p, "amo")
    assert p.profiles["POSE"] is p.profiles["UFO"]
    q = _neutral(p.editor.m, p.editor.w, p.editor.ref.default)
    assert p.ufo_model == args.model
    assert p.policy.policy.selected_step == (14000 if args.model == "192m" else 16000)
    features = p.editor.ref.features(q)
    original = teacher_b.run(["z"], features)[0][0]
    expected = p.editor.ref.backward.run(["z"], features)[0][0]
    packet = dict(qpos=q, z=original, state=features["state"][0], privileged_state=features["privileged_state"][0])
    if args.model == "192m":
        assert np.linalg.norm(expected-original) > 1.
        assert p.policy.policy.policy_sha256 == NEW_C
        assert p.policy.policy.manifest["actor_sha256"] == NEW_ACTOR
        assert p.policy.policy.manifest["backward_sha256"] == NEW_B
        with np.testing.assert_raises(ValueError):
            p.editor.video(dict(z=original), q[7:])
    for values in ({}, {"enabled": False}, dict(feedback=True, xy=np.zeros(2), yaw=0.)):
        for sent in (original, -original):
            p.editor.reset()
            got = p.editor.video(dict(packet, z=sent), q[7:], **values)
            np.testing.assert_array_equal(got, expected if args.model == "192m" else sent)
    p.editor.reset()
    samples, poses = [], []
    # Truth is paired offline by the raw sensor timestamp, never fed to either policy.
    truth, estimated = {}, []
    sensor = p.env.sensor_callback

    # Same 200 Hz simulation clock as the sensor tap. Diagnostics never enter control.
    foot_ids = [p.env.model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    is_foot = np.isin(p.env.model.geom_bodyid, foot_ids)
    ground = p.env.model.geom_bodyid == 0
    unsupported = longest = 0

    def pair(data):
        nonlocal unsupported, longest
        truth[round(data.time, 6)] = data.qpos[:7].copy()
        if p.real_state in ("WALK", "RESETTING_VISION", "TRACKING"):
            a, b = data.contact.geom.T
            touching = np.any(((ground[a] & is_foot[b]) | (ground[b] & is_foot[a])) & (data.contact.dist <= 0))
            unsupported = 0 if touching else unsupported + 1
            longest = max(longest, unsupported)
        sensor(data)

    p.env.sensor_callback = pair
    buttons, axes = {}, dict.fromkeys(("LeftX", "LeftY", "RightX", "RightY"), 0.)
    get = p.ctrl_manager.get_ctrl_data

    def controls(data):
        ctrl = get(data)
        ctrl["UnitreeCtrl"] = dict(buttons=buttons, axes=axes)
        return ctrl
    p.ctrl_manager.get_ctrl_data = controls

    def cycle(key="", stream=True, go=False, edit=False, xy=True):
        buttons.clear()
        if key:
            buttons[key] = True
        axes.update(LeftY=.95 if go else 0., RightY=.8 if edit else 0.)
        if edit:
            buttons["L1"] = True
        server.poll(teacher)
        if stream:
            q[7 + 18] = p.editor.ref.default[18] + .12 * np.sin(p.timestep * .04)
            features = p.editor.ref.features(q)
            z = teacher_b.run(["z"], features)[0][0]
            camera.sendto(encode_packet(
                "teacher", p.timestep, time.monotonic(), z, session_id=teacher.session_id,
                sample_time=p.timestep * p.dt, root_position=q[:3], root_quaternion=q[3:7],
                qpos=q, xy_valid=bool(feedback and xy), state=features["state"][0], privileged_state=features["privileged_state"][0]),
                endpoint)
        start = time.monotonic()
        p.step()
        elapsed = time.monotonic() - start
        if p._observing and p.real_state in ("WALK", "RESETTING_VISION", "TRACKING"):
            samples.append(elapsed)
            poses.append(p.env.data.qpos[:3].copy())
            if feedback and p._estimate.get("position_valid"):
                snapshot = p._estimate
                angle = snapshot["position_yaw"]
                if angle is None:
                    angle = p._measured_yaw()
                estimated.append((round(snapshot["timestamp"], 6), snapshot["position_xy"], angle))
        assert not p._fault_stop, p.stop_reason
        assert p.policy.policy.actor is actor
        time.sleep(max(0., p.dt - (time.monotonic() - start)))

    def wait(state, limit=310):
        for _ in range(limit):
            cycle()
            if p.real_state == state:
                return
        raise AssertionError((state, p.real_state, p.stop_reason, p.metrics()["estimator"]))

    try:
        cycle()
        cycle("A")
        wait("PREPARED")
        cycle("Y")
        wait("WALK")
        hist = p.policy.policy.history
        start_xy = p.env.data.qpos[:2].copy()
        for i in range(100):
            cycle(go=35 <= i < 85, stream=False)
        walk_xy = p.env.data.qpos[:2].copy() - start_xy
        assert p.real_state == "WALK" and p._walking_unlocked
        cycle("B")
        wait("TRACKING")
        for i in range(80):
            cycle(go=30 <= i < 60, edit=30 <= i < 60)
        assert p.real_state == "TRACKING"
        assert any(r["z_source"] == "video" and r["edit"]["palms"][0][2] > .01
                   and np.linalg.norm(r["edit"]["velocity"]) > .01 for r in p.video_metrics)
        cycle("Y")
        assert p.real_state == "WALK"
        for _ in range(40):
            cycle()
        cycle("B")
        wait("TRACKING")
        for _ in range(35):
            cycle(stream=False)
        assert p.real_state == "WALK" and not p.editor.palms.any()
        assert p._epoch == 1 and p.policy.policy.history is hist
        for _ in range(30):
            cycle()
        assert p.real_state == "WALK"  # recovery needs B
        if feedback:
            assert p._estimate["position_source"] == ("mt" if cfg.mt_release else "h")
            assert p._estimate["count"] == (600 if cfg.mt_release else 200)
            assert any(r["position_valid"] and r["position_xy"] is not None for r in p.video_metrics)
            cycle("B")
            wait("TRACKING")
            cycle(xy=False)
            assert p.real_state == "WALK"
            for _ in range(30):
                cycle()
            cycle("B")
            wait("TRACKING")
            real_latest = p.estimator.latest

            def dropout(*a, **kw):
                return dict(real_latest(*a, **kw), position_valid=False, position_xy=None,
                            position_status=0, position_lost=12, position_fault=False)

            p.estimator.latest = dropout
            for _ in range(5):
                cycle()
                assert p.real_state == "TRACKING"
            cycle()
            p.estimator.latest = real_latest
            assert p.real_state == "WALK"
        cycle("R2")
        assert p.real_state == "STOPPED" and p._observing is False
        report = dict(model=p.ufo_model, yaw_step=p.policy.policy.selected_step,
                      walk_xy_m=walk_xy.tolist(), max_no_foot_contact_ms=5 * longest,
                      yaw_mae_deg=float(np.rad2deg(np.mean([abs(row["yaw_error_rad"]) for row in p.video_metrics]))),
                      states=[r["state"] for r in p.events], counts=dict(p.counts),
                      mujoco=mujoco.__version__, position=p.position_source, min_height=float(np.min(poses, axis=0)[2]),
                      max_tilt=max(row["base_tilt_rad"] for row in p.video_metrics),
                      p99_ms=1000 * np.percentile(samples, 99), over20ms=int(np.sum(np.array(samples) > .02)),
                      samples=len(samples), epoch=p._epoch, robot_connected=False,
                      actor_ms=(1000 * np.percentile(p.model_times["UFO"], [50, 95, 99])).tolist(),
                      control_ms=(1000 * np.percentile(samples, [50, 95, 99])).tolist())
        if feedback:
            from robojudo.policy.ufo_heading_policy import heading
            actual = np.array([truth[t][:2] for t, _, _ in estimated])
            xy = np.array([x for _, x, _ in estimated])
            delta = heading(truth[estimated[0][0]][3:7]) - estimated[0][2]
            c, s = np.cos(delta), np.sin(delta)
            errors = (xy - xy[0]) @ np.array([[c, s], [-s, c]]) - (actual - actual[0])
            report.update(estimator_xy_rmse_m=float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
                          paired_samples=len(errors), usable=sum(bool(r["position_valid"]) for r in p.video_metrics),
                          estimator_p99_ms=1000*p._estimate["compute_p99_s"],
                          peak_xy_error=float(max(np.linalg.norm(r["edit"]["xy_error"]) for r in p.video_metrics)))
        print(json.dumps(report))
        metrics = p.metrics()
        assert metrics["ufo_model"] == args.model
        assert metrics["correction_fallback_count"] == 0
        json.dumps(metrics)
        assert report["min_height"] > .45
    finally:
        p.safe_stop()
        p.ctrl_manager.shutdown()
        p.env.shutdown()
        camera.close()
        server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--model", choices=("stable", "192m"), default="stable")
    parser.add_argument("--new-assets")
    parser.add_argument("--xml")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--h-release")
    group.add_argument("--mt-release")
    with tempfile.TemporaryDirectory() as directory:
        check(parser.parse_args(), Path(directory))
