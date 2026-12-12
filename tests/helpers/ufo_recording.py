"""Finite, camera-free G1 rendering/encoding integration check."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from robojudo.config.g1.env.g1_ufo_m0_env_cfg import G1UfoM0MujocoEnvCfg
from robojudo.environment.mujoco_env import MujocoEnv
from robojudo.video.sim_recording import CameraPublisher, RecordingSession, SimulationPublisher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--display_ref", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--reset-midway", action="store_true")
    args = parser.parse_args()
    session = RecordingSession("c-full4", "teacher" if args.display_ref else "tcn-gru",
                               root=Path(args.output), with_reference=args.display_ref, record=not args.no_record, display=args.live)
    env = camera = simulation = reference = display = None
    try:
        env = MujocoEnv(G1UfoM0MujocoEnvCfg(render=False), "cpu")
        camera = CameraPublisher(session.socket_path)
        simulation = SimulationPublisher(session.socket_path, env)
        if args.display_ref:
            from robojudo.video.vision_worker import _load_bundle, Sample
            from robojudo.video.reference_display import ReferenceDisplay, ReferencePublisher
            _load_bundle(Path(__file__).resolve().parents[2] / ".local/rgb_bfm/original_pipeline")
            from lib.util.ufo_bfm import source_adapter
            adapter = source_adapter()
            if not args.live:
                display = ReferenceDisplay()
            reference = ReferencePublisher(display.socket_path if display else None, adapter, session.socket_path)
        began = time.monotonic()
        recording_began = None
        costs = []
        while recording_began is None or time.monotonic() - recording_began < 4:
            now = time.monotonic()
            if now - began > 25:
                raise TimeoutError("Recording did not become ready")
            status = json.loads((session.directory / "recording.json").read_text())
            if status["status"] in ("recording", "displaying") and recording_began is None:
                recording_began = now
            env.data.qpos[2] = 0.8
            if reference:
                # Translate away from the fixed origin to exercise lens expansion.
                elapsed = 0 if recording_began is None else now-recording_began
                env.data.qpos[:2] = [1.8*elapsed, -.6*elapsed]
            env.data.qpos[env.model.jnt_qposadr[env.model.joint("left_shoulder_pitch_joint").id]] = 0.4 * np.sin(
                now - began
            )
            mujoco.mj_forward(env.model, env.data)
            rgb = np.zeros((360, 640, 3), dtype=np.uint8)
            rgb[:, :, 0] = 190
            x = int((now - began) * 100) % 540
            rgb[100:260, x : x + 100] = [20, 220, 50]
            camera.offer(rgb, now)
            publish_started = time.perf_counter()
            simulation.publish("RECORDING TEST")
            if reference:
                dof = np.array([env.data.qpos[env.model.joint(name).qposadr[0]] for name in adapter.model_joint_names])
                dof[adapter.model_joint_names.index("left_shoulder_pitch_joint")] = .9 * np.sin(now - began + .6)
                # Teacher starts 90deg away and has a different displacement,
                # emulating separate visual/control coordinate systems.
                state = dict(root_position=np.array([3+.45*elapsed, 4+1.5*elapsed, .8]),
                             root_quaternion=np.array([np.sqrt(.5),0,0,np.sqrt(.5)]), dof=dof)
                index = int((now - began) * 30)
                reset_at = recording_began+2 if args.reset_midway and recording_began and elapsed>2.1 else None
                reference.publish(Sample(index, index, index/30, now-.05, None), state, 1,
                                  reset_id='test-reset' if reset_at else None, reset_at=reset_at)
            costs.append(time.perf_counter() - publish_started)
            session.check()
            time.sleep(0.02)
    finally:
        if reference is not None:
            reference.close()
        if display is not None:
            display.close()
        if camera is not None:
            camera.close()
        if simulation is not None:
            simulation.close()
        if env is not None:
            env.shutdown()
        session.close()
    print(json.dumps(dict(directory=str(session.directory), robot_connected=False)))
    report = json.loads((session.directory / "recording.json").read_text())
    assert report["status"] == "complete", report
    assert report["frames"] >= 40, report
    if args.display_ref:
        assert report["received_references"] > 20
        assert (report['width'],report['height']) == (960,1620)
        assert abs(report['reference_alignment']['yaw_offset_rad'] + np.pi/2) < 1e-6
        if not args.reset_midway:
            assert report['fixed_camera']['fixed_fov_degrees'] > 45
        if not args.no_record:
            frame_log = [json.loads(line) for line in (session.directory/'frames.jsonl').read_text().splitlines()]
            if not args.reset_midway:
                assert frame_log[-1]['reference_display_position'][0] > 3
                assert frame_log[-1]['simulation_position'][0] > frame_log[-1]['reference_display_position'][0]
                assert all(a['fixed_fov_degrees'] <= b['fixed_fov_degrees'] for a,b in zip(frame_log,frame_log[1:]))
            assert (session.directory / "decoder_reference.jsonl").exists()
        else:
            assert not (session.directory/'record.mp4').exists()
            assert not (session.directory/'decoder_reference.jsonl').exists()
        if args.reset_midway:
            assert len(report['alignment_history'])==2
            assert report['alignment_history'][-1]['reset_id']=='test-reset'
            assert report['alignment_history'][-1]['simulation_origin'][0]>3
        if display:
            assert not Path(display.socket_path).exists()
            assert display.process.poll() == 0
    assert report["received_rgb"] > 20 and report["received_states"] > 20, report
    (session.directory / "publish_cost.json").write_text(
        json.dumps(dict(p95_ms=float(np.percentile(costs, 95) * 1000), max_ms=float(max(costs) * 1000)))
    )


if __name__ == "__main__":
    main()
