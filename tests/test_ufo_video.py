"""Hardware-free tests for the video latent boundary and safety state."""

import json
import os
import socket
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from box import Box

from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
from robojudo.controller.latent_ctrl import LatentCtrl
from robojudo.config.config_manager import ConfigManager
from robojudo.pipeline.ufo_m0_pipeline import UfoM0Pipeline
from robojudo.video.latent_packet import decode_packet, encode_packet
from test_ufo_m0_real import fake_pipeline


class LatentCtrlTests(unittest.TestCase):
    def test_file_timeline_end_and_variant(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            z = np.tile(np.eye(1, 256, dtype=np.float32)[0] * 16, (3, 1))
            np.save(root / "z.npy", z)
            np.save(root / "timestamps.npy", [0.0, 0.04, 0.08])
            (root / "latent_metadata.json").write_text(json.dumps({"variant": "tcn"}))
            with self.assertRaises(ValueError):
                LatentCtrl(LatentCtrlCfg(source="file", z_dir=str(root), variant="tcn-gru"))
            ctrl = LatentCtrl(LatentCtrlCfg(source="file", z_dir=str(root), variant="tcn", control_dt=0.02))
            ctrl.set_playing(True)
            for _ in range(5):
                ctrl.post_step_callback()
            self.assertEqual(ctrl.get_data()["frame_id"], 2)
            self.assertTrue(ctrl.get_data()["ended"])
            ctrl.reset()
            self.assertEqual(ctrl.get_data()["frame_id"], 0)
            self.assertFalse(ctrl.get_data()["ended"])

    def test_socket_latest_packet_and_staleness(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "latent.sock")
            ctrl = LatentCtrl(LatentCtrlCfg(source="socket", socket_path=path,
                                           variant="tcn-gru", stale_seconds=0.02),
                              env=SimpleNamespace(cfg_env=SimpleNamespace(is_sim=True)))
            z = np.zeros(256, np.float32)
            z[0] = 16
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(encode_packet("tcn", 1, time.monotonic(), z), path)
                sender.sendto(encode_packet("tcn-gru", 2, time.monotonic(), z), path)
                sender.sendto(encode_packet("tcn-gru", 1, time.monotonic(), z), path)
            data = ctrl.get_data()
            self.assertEqual(data["frame_id"], 2)
            self.assertTrue(data["valid"])
            self.assertEqual(decode_packet(encode_packet("tcn-gru", 2, time.monotonic(), z))[0], "tcn-gru")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(encode_packet("tcn-gru", 0, time.monotonic(), z,
                                            session_id=99), path)
            restarted = ctrl.get_data()
            self.assertEqual(restarted["frame_id"], 0)
            self.assertEqual(restarted["session_id"], 99)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(encode_packet("tcn-gru", 1, time.monotonic(), np.zeros(256, np.float32),
                                            session_id=99, person_lost=True), path)
                sender.sendto(encode_packet("tcn-gru", 0, time.monotonic(), z,
                                            session_id=100), path)
            lost = ctrl.get_data()
            self.assertTrue(lost["person_lost"])
            self.assertFalse(lost["valid"])
            recovered = ctrl.get_data()
            self.assertFalse(recovered["person_lost"])
            self.assertTrue(recovered["valid"])
            captured = time.monotonic() - 1.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(encode_packet("tcn-gru", 1, captured, z, session_id=100, held=True), path)
            held = ctrl.get_data()
            self.assertTrue(held["valid"] and held["held"])
            self.assertEqual(held["capture_time"], captured)
            np.testing.assert_array_equal(held["z"], z)
            time.sleep(0.03)
            self.assertFalse(ctrl.get_data()["valid"])
            ctrl.shutdown()
            self.assertFalse(Path(path).exists())


class SimVideoMetricsTests(unittest.TestCase):
    def test_first_latent_records_tilt_and_continues_base_callback(self):
        pipeline = fake_pipeline()
        pipeline._real_mode = False
        pipeline._video_mode = True
        pipeline.video_metrics = []
        pipeline.env.cfg_env = SimpleNamespace(is_sim=True)
        pipeline.env.data = SimpleNamespace(qpos=np.array([0., 0., .8]))
        latent = SimpleNamespace(capture_time=9.9)
        pipeline.ctrl_manager.controllers = {"LatentCtrl": SimpleNamespace(inst=latent)}
        ctrl_data = {"LatentCtrl": {"frame_id": 29, "produced_time": 9.95,
                                   "sample_time": .966, "source_frame_id": 29, "session_id": 1}}
        target = np.zeros(29)
        for pitch in (0., .3):
            with self.subTest(pitch=pitch):
                pipeline.env.base_quat = np.array([0., np.sin(pitch / 2), 0., np.cos(pitch / 2)])
                with patch("robojudo.pipeline.ufo_m0_pipeline.time.monotonic", return_value=10.), \
                        patch("robojudo.pipeline.rl_pipeline.RlPipeline.post_step_callback") as parent:
                    pipeline.post_step_callback({}, ctrl_data, {"latent_frame": 29}, target)
                parent.assert_called_once_with({}, ctrl_data, {"latent_frame": 29}, target)
                metric = pipeline.video_metrics[-1]
                self.assertAlmostEqual(metric["base_tilt_rad"], pitch)
                self.assertEqual(metric["base_height_m"], .8)
                self.assertAlmostEqual(metric["capture_to_pd_s"], .1)
                self.assertAlmostEqual(metric["produce_to_pd_s"], .05)
                self.assertEqual(metric["latent_frame"], 29)


class RealVideoStateTests(unittest.TestCase):
    def test_sim_stale_returns_without_old_policy_input_and_recovers_repeatedly(self):
        pipeline = fake_pipeline()
        pipeline._real_mode = False
        pipeline._video_mode = True
        pipeline.freq = 2
        pipeline.video_sim_done = False
        pipeline._video_seen = True
        pipeline._video_sim_return_start = None
        pipeline._video_sim_return_step = 0
        pipeline._video_sim_return_reason = None
        pipeline._video_sim_waiting_person = False
        latent = SimpleNamespace(set_playing=lambda _: None)
        pipeline.ctrl_manager.controllers = {"LatentCtrl": SimpleNamespace(inst=latent)}
        stale = {"LatentCtrl": {"valid": False, "ended": False, "person_lost": False}}
        fresh = {"LatentCtrl": {"valid": True, "ended": False, "person_lost": False}}
        for cycle in range(2):
            for step in range(int(pipeline.RETURN_SECONDS * pipeline.freq)):
                # Return True prevents policy inference, even if fresh data arrives mid-return.
                self.assertTrue(pipeline._video_sim_step(stale if step == 0 else fresh, False))
                self.assertEqual(pipeline._video_sim_return_step, step + 1)
            self.assertFalse(pipeline.video_sim_done)
            self.assertTrue(pipeline._video_sim_waiting_person)
            np.testing.assert_allclose(pipeline.env.targets[-1], pipeline.env.dof_cfg.default_pos)
            self.assertTrue(pipeline._video_sim_step(stale, False))
            self.assertEqual(pipeline.policy.reset_count, cycle)
            self.assertTrue(pipeline._video_sim_step(fresh, False))
            self.assertEqual(pipeline.policy.reset_count, cycle + 1)
            self.assertFalse(pipeline._video_sim_step(fresh, False))

    def test_sim_person_loss_returns_to_standing_then_accepts_new_latent(self):
        pipeline = fake_pipeline()
        pipeline._real_mode = False
        pipeline._video_mode = True
        pipeline.freq = 2
        pipeline.video_sim_done = False
        pipeline._video_seen = True
        pipeline._video_sim_return_start = None
        pipeline._video_sim_return_step = 0
        pipeline._video_sim_return_reason = None
        pipeline._video_sim_waiting_person = False
        latent = SimpleNamespace(set_playing=lambda _: None)
        pipeline.ctrl_manager.controllers = {"LatentCtrl": SimpleNamespace(inst=latent)}
        lost = {"LatentCtrl": {"valid": False, "ended": False, "person_lost": True}}
        for _ in range(int(pipeline.RETURN_SECONDS * pipeline.freq)):
            self.assertTrue(pipeline._video_sim_step(lost, False))
        self.assertTrue(pipeline._video_sim_waiting_person)
        np.testing.assert_allclose(pipeline.env.targets[-1], pipeline.env.dof_cfg.default_pos)
        fresh = {"LatentCtrl": {"valid": True, "ended": False, "person_lost": False}}
        self.assertTrue(pipeline._video_sim_step(fresh, False))
        self.assertEqual(pipeline.policy.reset_count, 1)
        self.assertFalse(pipeline._video_sim_step(fresh, False))
        ended = {"LatentCtrl": {"valid": True, "ended": True, "person_lost": False}}
        for _ in range(int(pipeline.RETURN_SECONDS * pipeline.freq)):
            self.assertTrue(pipeline._video_sim_step(ended, False))
        self.assertTrue(pipeline.video_sim_done)

    def test_real_video_requires_explicit_robot_gate_before_environment_creation(self):
        cfg = ConfigManager("g1_ufo_video_real_stream").get_cfg()
        with patch.dict(os.environ, {"UFO_REAL_ROBOT_OK": ""}):
            with self.assertRaisesRegex(RuntimeError, "UFO_REAL_ROBOT_OK=1"):
                UfoM0Pipeline(cfg)

    def test_stream_does_not_infer_before_b_or_after_stale_fault(self):
        pipeline = fake_pipeline()
        pipeline._video_mode = True
        latent = SimpleNamespace(cfg_ctrl=SimpleNamespace(source="tcp"), ended=False,
                                 set_playing=lambda enabled: None, reset=lambda: None)
        pipeline.ctrl_manager.controllers = {"LatentCtrl": SimpleNamespace(inst=latent)}
        pipeline.policy.motion = None
        standing = len(pipeline.env.targets)

        def cycle(*, valid=True, **buttons):
            state = {name: bool(buttons.get(name, False)) for name in pipeline.BUTTONS}
            ctrl_data = Box({"UnitreeCtrl": {"buttons": state},
                             "LatentCtrl": {"valid": valid, "ended": False}, "COMMANDS": []})
            feedback = Box({"dof_pos": pipeline.env.dof_pos, "dof_vel": np.zeros(29),
                            "base_quat": pipeline.env.base_quat, "base_ang_vel": np.zeros(3)})
            return pipeline.pre_policy_step(feedback, ctrl_data)

        self.assertTrue(cycle())
        self.assertEqual(len(pipeline.env.targets), standing)
        self.assertTrue(cycle(A=True))
        for _ in range(pipeline.INIT_STEPS - 1):
            cycle()
        self.assertEqual(pipeline.real_state, "STANDING")
        self.assertFalse(cycle(B=True))
        self.assertEqual(pipeline.real_state, "TRACKING")
        self.assertTrue(cycle(valid=False))
        self.assertEqual(pipeline.real_state, "STOPPED")
        self.assertTrue(pipeline._fault_stop)
        self.assertTrue(cycle(A=True))
        self.assertEqual(pipeline.real_state, "STOPPED")


if __name__ == "__main__":
    unittest.main()
