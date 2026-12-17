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
    cfg.control_input = "unitree"  # simulated UnitreeCtrl, no G1 or DDS
    if args.xml:
        cfg.env.xml = args.xml
    if args.assets:
        cfg.policy.model_dir = str(args.assets / "ufo_c_full4")
        cfg.policy.policy_path = str(args.assets / "ufo_c_full4/best.pt")
        cfg.backward_path = str(args.assets / "backward_encoder.onnx")
    cfg.h_release = args.h_release
    p = pipeline_registry.get(cfg.pipeline_type)(cfg)
    actor = p.policy.policy.actor
    assert not hasattr(p, "amo")
    assert p.profiles["POSE"] is p.profiles["UFO"]
    q = _neutral(p.editor.m, p.editor.w, p.editor.ref.default)
    samples, poses = [], []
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
            z = p.editor.ref.backward.run(["z"], features)[0][0]
            camera.sendto(encode_packet(
                "teacher", p.timestep, time.monotonic(), z, session_id=teacher.session_id,
                sample_time=p.timestep * p.dt, root_position=q[:3], root_quaternion=q[3:7],
                qpos=q, xy_valid=bool(args.h_release and xy), state=features["state"][0], privileged_state=features["privileged_state"][0]),
                endpoint)
        start = time.monotonic()
        p.step()
        elapsed = time.monotonic() - start
        if p._observing and p.real_state in ("WALK", "RESETTING_VISION", "TRACKING"):
            samples.append(elapsed)
            poses.append(p.env.data.qpos[:3].copy())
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
        for i in range(100):
            cycle(go=35 <= i < 85, stream=False)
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
        if cfg.h_release:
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
                return dict(real_latest(*a, **kw), h_valid=False, h_xy=None, h_status=1, h_lost=12)

            p.estimator.latest = dropout
            for _ in range(5):
                cycle()
                assert p.real_state == "TRACKING"
            cycle()
            p.estimator.latest = real_latest
            assert p.real_state == "WALK"
        cycle("R2")
        assert p.real_state == "STOPPED" and p._observing is False
        report = dict(states=[r["state"] for r in p.events], counts=dict(p.counts),
                      mujoco=mujoco.__version__, h=bool(cfg.h_release), min_height=float(np.min(poses, axis=0)[2]),
                      max_tilt=max(row["base_tilt_rad"] for row in p.video_metrics),
                      p99_ms=1000 * np.percentile(samples, 99), over20ms=int(np.sum(np.array(samples) > .02)),
                      samples=len(samples), epoch=p._epoch, robot_connected=False,
                      actor_ms=(1000 * np.percentile(p.model_times["UFO"], [50, 95, 99])).tolist(),
                      control_ms=(1000 * np.percentile(samples, [50, 95, 99])).tolist())
        print(json.dumps(report))
        json.dumps(p.metrics())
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
    parser.add_argument("--xml")
    parser.add_argument("--h-release")
    with tempfile.TemporaryDirectory() as directory:
        check(parser.parse_args(), Path(directory))
