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
    args = parser.parse_args()
    session = RecordingSession("c-full4", "tcn-gru", root=Path(args.output))
    env = camera = simulation = None
    try:
        env = MujocoEnv(G1UfoM0MujocoEnvCfg(render=False), "cpu")
        camera = CameraPublisher(session.socket_path)
        simulation = SimulationPublisher(session.socket_path, env)
        began = time.monotonic()
        recording_began = None
        costs = []
        while recording_began is None or time.monotonic() - recording_began < 4:
            now = time.monotonic()
            if now - began > 25:
                raise TimeoutError("Recording did not become ready")
            status = json.loads((session.directory / "recording.json").read_text())
            if status["status"] == "recording" and recording_began is None:
                recording_began = now
            env.data.qpos[2] = 0.8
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
            costs.append(time.perf_counter() - publish_started)
            session.check()
            time.sleep(0.02)
    finally:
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
    assert report["received_rgb"] > 20 and report["received_states"] > 20, report
    (session.directory / "publish_cost.json").write_text(
        json.dumps(dict(p95_ms=float(np.percentile(costs, 95) * 1000), max_ms=float(max(costs) * 1000)))
    )


if __name__ == "__main__":
    main()
