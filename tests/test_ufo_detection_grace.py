"""Actual streaming/packet/controller contracts for ten missed detections."""
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robojudo.controller.latent_ctrl import LatentCtrl
from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
from robojudo.pipeline.ufo_heading_pipeline import UfoHeadingPipeline
from robojudo.policy.ufo_heading_policy import YawAlignment
from robojudo.video.latent_packet import decode_packet, encode_packet
from robojudo.video.vision_fast import FastVisionWorker
from robojudo.video.vision_source import Frame
from robojudo.video.vision_worker import VisionWorker


def frame(i):
    return Frame(i, None, 1000. + i / 30., i / 30.)


def worker(cls, variant, misses):
    w = object.__new__(cls)
    w.WINDOW, w.STRIDE = 4, 1
    w.variant = variant
    w.frame_count = w.result_count = w.resets = w.gap_samples = w.samples_skipped = 0
    w.first_capture_time = None
    w.person_loss_reported = False
    w.feature_seconds = deque()
    w.reset_stream()
    w._feature = lambda f, **_: None if f.index in misses else torch.ones(1024)
    w.head_calls = []

    def infer(count):
        sample = w.samples[-1]
        w.head_calls.append(sample.index)
        z = np.zeros(256, np.float32)
        z[sample.index % 256] = 16
        if variant == 'tcn-gru':
            w.last_root_reference = (sample.index, np.array([sample.index, 0., 0.]), np.array([1., 0., 0., 0.]))
        w.last_emitted = sample.index
        w.last_output_sample = sample
        return [(sample, z, False)]
    w._window_results = infer
    return w


@pytest.mark.parametrize('cls', [VisionWorker, FastVisionWorker])
@pytest.mark.parametrize('variant', ['tcn', 'tcn-gru'])
def test_nine_misses_hold_exact_reference_and_recovery_preserves_session(cls, variant):
    w = worker(cls, variant, set(range(4, 13)) | set(range(14, 23)))
    session = w.session_id
    outputs = []
    for batch in w.process([frame(i) for i in range(24)], finalize=False):
        sample, z, _ = batch[-1]
        root = w.last_root_reference
        outputs.append((sample, z, root))
    assert w.resets == 0 and w.session_id == session
    assert w.held_references == 18 and w.detection_misses == 18
    assert w.head_calls == [3, 13, 23]
    assert all(z is not None for _, z, _ in outputs)
    for start in (0, 10):
        actual, z, root = outputs[start]
        assert not actual.held
        for held, held_z, held_root in outputs[start + 1:start + 10]:
            assert held.held and held.captured_at == actual.captured_at
            assert held.source_frame_id == actual.source_frame_id
            assert held.index > actual.index and held.sample_time > actual.sample_time
            np.testing.assert_array_equal(held_z, z)
            if variant == 'tcn-gru':
                np.testing.assert_array_equal(held_root[1], root[1])
                np.testing.assert_array_equal(held_root[2], root[2])


@pytest.mark.parametrize('cls', [VisionWorker, FastVisionWorker])
def test_tenth_miss_reports_loss_once_and_recovery_requires_new_window(cls):
    w = worker(cls, 'tcn-gru', set(range(4, 16)))
    session = w.session_id
    rows = [b[-1] for b in w.process([frame(i) for i in range(20)], finalize=False)]
    assert [s.index for s, z, _ in rows if z is None] == [13]
    assert sum(s.held for s, _, _ in rows) == 9
    assert w.resets == 1 and session != w.session_id
    assert w.head_calls == [3, 19]
    assert not rows[-1][0].held


def test_startup_without_reference_never_invents_a_hold():
    w = worker(VisionWorker, 'tcn', set(range(12)))
    rows = [b[-1] for b in w.process([frame(i) for i in range(12)], finalize=False)]
    assert len(rows) == 1 and rows[0][0].index == 9 and rows[0][1] is None
    assert not getattr(w, 'held_references', 0)


class Socket:
    def __init__(self):
        self.packets = deque()
    def recv(self, size):
        if not self.packets:
            raise BlockingIOError
        return self.packets.popleft()


@pytest.mark.parametrize('variant', ['tcn', 'tcn-gru'])
def test_hold_crosses_age_limit_but_tenth_loss_and_transport_stall_still_invalidate(monkeypatch, variant):
    now = [1000.]
    monkeypatch.setattr('robojudo.controller.latent_ctrl.time.monotonic', lambda: now[0])
    c = object.__new__(LatentCtrl)
    c.cfg_ctrl = LatentCtrlCfg(source='socket', variant=variant, max_age_seconds=.2, stale_seconds=.2)
    c.zs = c.tcp_receiver = None
    c.socket = Socket()
    c.reset()
    w = worker(FastVisionWorker, variant, set(range(4, 14)))
    alignment = None
    for batch in w.process([frame(i) for i in range(14)], finalize=False):
        sample, z, _ = batch[-1]
        now[0] = frame(sample.index).captured_at + .04
        root = {}
        if variant == 'tcn-gru' and z is not None:
            _, p, q = w.last_root_reference
            root = dict(root_position=p, root_quaternion=q)
        packet = encode_packet(variant, sample.index, sample.captured_at,
                               z if z is not None else np.zeros(256, np.float32),
                               session_id=w.session_id, source_frame_id=sample.source_frame_id,
                               sample_time=sample.sample_time, produced_time=now[0],
                               person_lost=z is None, held=sample.held, **root)
        decoded = decode_packet(packet)
        assert decoded.held == sample.held and decoded.capture_time == sample.captured_at
        c.socket.packets.append(packet)
        source = c.get_data()
        if z is None:
            assert source['person_lost'] and not source['valid']
            continue
        assert source['valid']
        if variant == 'tcn-gru':
            alignment = alignment or YawAlignment(source)
            assert alignment.update(source) == 0.
            pipeline = SimpleNamespace(_clock=lambda: now[0], cfg=SimpleNamespace(visual_timeout_s=.2),
                                       real_state='TRACKING', policy=SimpleNamespace(policy=SimpleNamespace(alignment=alignment)))
            assert UfoHeadingPipeline._valid_source(pipeline, source)
        if sample.index == 12:
            assert source['held'] and source['age'] > .3
            now[0] += .201  # No new camera decision: ordinary timeout still applies.
            assert not c.get_data()['valid']
            if variant == 'tcn-gru':
                assert not UfoHeadingPipeline._valid_source(pipeline, source)


@pytest.mark.parametrize('flags', [dict(eof=True), dict(person_lost=True)])
def test_hold_flag_cannot_hide_eof_or_loss(flags):
    with pytest.raises(ValueError):
        encode_packet('tcn', 1, 1., np.zeros(256, np.float32), produced_time=2., held=True, **flags)
