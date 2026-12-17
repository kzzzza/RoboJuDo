"""Local datagrams and causal teacher references, no camera or robot SDK."""
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


@contextmanager
def isolated_modules():
    # Import the real worker, transport and controller without constructing the
    # registry of hardware devices. Leave previously imported packages intact.
    root = Path(__file__).resolve().parents[1] / "robojudo"
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name == "robojudo" or name.startswith("robojudo."):
                del sys.modules[name]
        for name, path in [("robojudo", root), ("robojudo.video", root / "video"),
                           ("robojudo.controller", root / "controller")]:
            module = sys.modules[name] = ModuleType(name)
            module.__path__ = [str(path)]
        module.ctrl_registry = SimpleNamespace(register=lambda cls: cls)
        module.Controller = object
        sys.modules["robojudo.controller.ctrl_cfgs"] = SimpleNamespace(LatentCtrlCfg=object)
        yield


class TestEditableReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scope = isolated_modules()
        scope.__enter__()
        cls.addClassCleanup(scope.__exit__, None, None, None)
        from robojudo.controller.latent_ctrl import LatentCtrl
        from robojudo.video import latent_packet, teacher, vision_worker
        cls.ctrl_class = LatentCtrl
        cls.wire, cls.teacher, cls.worker = latent_packet, teacher, vision_worker

    def setUp(self):
        self.z = np.ones(256, np.float32)
        self.p = np.array([1., 2., .8], np.float32)
        self.q = np.array([.5, -.5, .5, .5], np.float32)
        self.root = dict(root_position=self.p, root_quaternion=self.q)
        self.fields = dict(qpos=np.r_[self.p, self.q, np.arange(29, dtype=np.float32)],
                           state=np.arange(64, dtype=np.float32),
                           privileged_state=np.arange(463, dtype=np.float32))

    def test_legacy_bytes_and_edit_validation(self):
        for magic, root in [(b"RZ02", {}), (b"RZ03", self.root)]:
            data = self.wire.encode_packet("teacher", 3, 10., self.z, produced_time=11., **root)
            expected = struct.pack("<4sBBIQIddd", magic, 5, 0, 3, 0, 3, 0., 10., 11.)
            expected += self.z.tobytes() + b"".join(v.tobytes() for v in root.values())
            self.assertEqual(data, expected)
            self.assertIsNone(self.wire.decode_packet(data).qpos)
        data = self.wire.encode_packet("teacher", 3, 10., self.z, produced_time=11.,
                                       **self.root, **self.fields)
        self.assertEqual(len(data), self.wire.EDIT_PACKET_BYTES)
        item = self.wire.decode_packet(data)
        for name, arr in self.fields.items():
            np.testing.assert_array_equal(getattr(item, name), arr)
        from robojudo.video.latent_transport import LatestTcpSender
        with self.assertRaises(ValueError):
            LatestTcpSender.send(None, data)
        for bad in [data[:-1], data + b"!", b"RZ03" + data[4:], data[:4] + b"\x03" + data[5:],
                    data[:-4] + struct.pack("<f", np.nan)]:
            with self.assertRaises(ValueError):
                self.wire.decode_packet(bad)
        for fields in [dict(qpos=np.zeros(36)), dict(state=None),
                       dict(privileged_state=np.full(463, np.inf))]:
            with self.assertRaises(ValueError):
                self.wire.encode_packet("teacher", 3, 10., self.z, **self.root, **(self.fields | fields))

    def test_current_token_required(self):
        from robojudo.video.token_xy import TokenXY
        xy = TokenXY([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], [0, -1, 0], 1.2, [1280, 720],
                     affine=np.zeros((5, 1024)), bias=[1., 0., .2, 0., 0.],
                     geometric=[[1., 1.], [0., 0.], [0., 0.]], tau=.045)
        worker = object.__new__(self.teacher.TeacherVisionWorker)
        worker.head = SimpleNamespace(
            adapter=SimpleNamespace(mapping=np.arange(29), target_indices=np.arange(29)),
            last_state=dict(**self.root, dof=np.zeros(29), **self.fields), last_index=0, root_xy=xy)
        for i, ok in [(0, False), (1, True), (2, False), (3, True), (15, False), (16, True)]:
            stamp = 2. + i / 30
            box = [560 + i, 200, 720 + i, 600] if i != 2 else None
            xy.update(self.p, box, stamp, visual=np.zeros(1024))
            worker.head.last_index = i
            sample = self.worker.Sample(i, i, i / 30, stamp, None)
            worker.last_output_sample = sample
            self.assertIs(worker.editable_fields(sample)["xy_valid"], ok)
            self.assertFalse(worker.editable_fields(replace(sample, held=True))["xy_valid"])
        xy.reset()
        self.assertFalse(worker.editable_fields(sample)["xy_valid"])
        worker.head.root_xy = SimpleNamespace(mode="box")
        self.assertFalse(worker.editable_fields(sample)["xy_valid"])
        worker.head.root_xy = None
        self.assertFalse(worker.editable_fields(sample)["xy_valid"])

    def test_flag_requires_current_rz04(self):
        def packet(**opts):
            return self.wire.encode_packet("teacher", 1, 20., self.z, **self.root, **opts)
        self.assertFalse(self.wire.decode_packet(packet(**self.fields)).xy_valid)
        good = packet(**self.fields, xy_valid=True)
        self.assertTrue(self.wire.decode_packet(good).xy_valid)
        self.assertEqual(len(good), len(packet(**self.fields)))
        for opts in ({}, dict(**self.fields, held=True), dict(**self.fields, eof=True)):
            with self.assertRaises(ValueError):
                packet(**opts, xy_valid=True)
            data = bytearray(packet(**opts))
            data[5] |= self.wire.FLAG_XY_VALID
            with self.assertRaises(ValueError):
                self.wire.decode_packet(data)

    def controller(self, channel):
        ctrl = object.__new__(self.ctrl_class)
        ctrl.cfg_ctrl = SimpleNamespace(variant="teacher", stale_seconds=.25, max_age_seconds=.25)
        ctrl.socket = channel
        ctrl.tcp_receiver = ctrl.zs = None
        channel.setblocking(False)
        ctrl.reset()
        return ctrl

    def test_local_stream_reset_hold_loss_and_legacy(self):
        rx, tx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        now = [100.]
        with rx, tx, patch.object(time, "monotonic", side_effect=lambda: now[0]):
            ctrl = self.controller(rx)
            def step(seq, capture, session=1, editable=True, held=False, lost=False, eof=False):
                packet = self.wire.encode_packet("teacher", seq, capture, self.z * (not lost),
                    session_id=session, source_frame_id=2 if held else seq, held=held,
                    person_lost=lost, eof=eof, xy_valid=editable and not (held or lost or eof),
                    **self.root, **(self.fields if editable else {}))
                tx.send(packet)
                return ctrl.get_data()
            self.assertFalse(step(1, 99.99)["valid"])
            out = step(2, 100.)
            self.assertIs(out["xy_valid"], True)
            out["state"][:] = -1
            np.testing.assert_array_equal(ctrl.get_data()["state"], self.fields["state"])
            now[0] += .1
            self.assertIn("qpos", step(3, 100., held=True))
            self.assertIs(ctrl.get_data()["xy_valid"], False)
            now[0] += .16
            self.assertNotIn("qpos", step(4, 100., held=True))
            self.assertNotIn("qpos", step(5, now[0], editable=False))
            self.assertIs(ctrl.get_data()["xy_valid"], False)
            self.assertIn("qpos", step(6, now[0]))
            self.assertTrue(step(7, now[0], editable=False, lost=True)["person_lost"])
            self.assertNotIn("qpos", ctrl.get_data())
            self.assertIn("qpos", step(0, now[0], session=2))
            now[0] += .3
            self.assertFalse(ctrl.get_data()["valid"])
            self.assertIs(ctrl.get_data()["xy_valid"], False)
            ctrl.reset()
            self.assertNotIn("qpos", step(8, now[0] - .01))
            self.assertIn("qpos", step(9, now[0]))
            self.assertNotIn("qpos", step(9, now[0], eof=True))
            self.assertIn("qpos", step(10, now[0]))
            tx.send(b"RZ04" + b"!" * self.wire.EDIT_PACKET_BYTES)
            self.assertFalse(ctrl.get_data()["valid"])
            self.assertNotIn("qpos", ctrl.get_data())

    def test_worker_local_path(self):
        for cls in [self.teacher.TeacherVisionWorker, self.teacher.FastTeacherVisionWorker]:
            worker = object.__new__(cls)
            worker.variant = "teacher"
            worker.session_id = 3
            worker.packets_sent = worker.latent_packets_sent = worker.result_count = 0
            worker.first_send_time = worker.last_send_time = None
            worker.capture_to_send = deque()
            adapter = SimpleNamespace(mapping=np.arange(28, -1, -1), target_indices=np.roll(np.arange(29), 2))
            dof = np.arange(29, dtype=np.float32)
            worker.head = SimpleNamespace(adapter=adapter, last_index=4,
                                        last_state=dict(**self.root, dof=dof, **self.fields))
            with tempfile.TemporaryDirectory() as folder, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as rx:
                endpoint = os.path.join(folder, "v")
                rx.bind(endpoint)
                ctrl = self.controller(rx)
                sample = self.worker.Sample(4, 2, 4 / 30, time.monotonic(), None)
                worker.last_output_sample = sample
                worker.last_root_reference = (4, self.p, self.q)

                def process(source, *, finalize, on_frame):
                    self.assertFalse(finalize)
                    yield [(sample, self.z, False)]

                worker.process = process
                opts = dict(camera=None, video="file", metrics_path=None, socket_path=endpoint, emit_editable=True)
                with self.assertRaises(ValueError):
                    worker.run(**opts)
                with self.assertRaises(ValueError):
                    worker.run(**opts, emit_root=True, tcp_host="localhost")
                with patch.object(self.worker, "replay_video", return_value=(frame for frame in ())):
                    worker.run(**opts, emit_root=True)
                out = ctrl.get_data()
                np.testing.assert_array_equal(out["z"], self.z)
                np.testing.assert_array_equal(out["qpos"][:7], np.r_[self.p, self.q])
                np.testing.assert_array_equal(out["qpos"][7:], np.roll(dof[::-1], 2))
                np.testing.assert_array_equal(out["state"], self.fields["state"])
                held = replace(sample, index=5, held=True)
                self.assertEqual(worker.editable_fields(held)["qpos"].shape, (36,))
                with self.assertRaises(ValueError):
                    worker.editable_fields(replace(held, source_frame_id=3))
                worker.head.last_state = None
                with self.assertRaises(ValueError):
                    worker.editable_fields(sample)


if __name__ == "__main__":
    unittest.main()
