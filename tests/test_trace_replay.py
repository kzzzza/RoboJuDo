"""Deterministic timing fixture, independent of robot SDK and GPU."""
from pathlib import Path
import tempfile
import sys
import unittest
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts"), str(root / "robojudo/video")]
import ufo_trace as trace
from latent_packet import encode_packet, decode_packet, ROOT_PACKET_BYTES
from ufo_trace_report import report


def replay():
    # A held sample uses the original capture time. Frame 2 is lost in transit.
    for seq, frame in enumerate([0, 0, 2, 3]):
        capture = 1 + frame / 30
        produced = 1 + seq / 30 + .005
        wire = encode_packet("teacher", seq, capture, np.ones(256, dtype=np.float32), session_id=17,
                             source_frame_id=frame, produced_time=produced, held=seq == 1,
                             root_position=np.zeros(3), root_quaternion=[1,0,0,0])
        assert len(wire) == ROOT_PACKET_BYTES
        item = decode_packet(wire)
        if not item.held:
            trace.mark("capture", at=capture, frame=frame)
            trace.mark("vision", at=capture+.001, frame=frame, capture=capture)
        trace.packet("ready", item, at=produced)
        trace.packet("send", item, at=produced+.001)
        if seq != 2:
            trace.packet("receive", item, at=produced+.002, transport="local")
    for i, seq in enumerate([0,0,1,1,1,3]):
        t = 1.010 + i*.020
        frame = 0 if seq < 2 else 3
        src = dict(session_id=17, frame_id=seq, source_frame_id=frame,
                   capture_time=1+frame/30, produced_time=1+seq/30+.005, held=seq==1)
        trace.mark("feedback", at=t, step=i, q=np.full(29, i*.02))
        trace.policy("consume", src, at=t+.001, step=i)
        trace.policy("command", src, at=t+.005, step=i, q=np.full(29, .2))
        trace.mark("cycle", at=t+(.022 if i==5 else .007), start=t, step=i)
    return list(trace._rows)


class Replay(unittest.TestCase):
    def test_trace_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial"
            trace.configure(path)
            try:
                self.assertTrue(trace.enabled)
                trace.mark("capture", frame=3)
                trace.flush()
                trace.flush()
                (result,) = path.glob("*.jsonl")
                self.assertIn('"frame": 3', result.read_text())
                second = path / "next"
                trace.configure(second)
                trace.mark("capture", frame=4)
                trace.configure(None)
                (next_file,) = second.glob("*.jsonl")
                self.assertNotIn('"frame": 3', next_file.read_text())
                self.assertIn('"frame": 4', next_file.read_text())
            finally:
                trace.configure(None)
            self.assertFalse(trace.enabled)

    def test_feedback_clock(self):
        rows = [
            dict(event="feedback", step=0, t=1., q=[0.], tick=0xffffffff),
            dict(event="consume", step=0, t=1.001, session=1, seq=0, frame=0, held=False),
            dict(event="command", step=0, t=1.003, session=1, seq=0, frame=0,
                 q=[.2], real=True, capture=.95, produced=.98),
            dict(event="feedback", step=1, t=1.02, q=[.1], tick=0, received_at=1.012),
        ]
        out = report(rows)
        self.assertAlmostEqual(out["metrics"]["command_first_observed_motion_ms"]["p95"], 9.)
        for tick, received in ((0, 1.002), (0xffffffff, 1.012), (0xfffffffe, 1.012), (1, None)):
            rows[-1].update(tick=tick, received_at=received)
            out = report(rows)
            self.assertEqual(out["counts"]["stale_feedback"], 1)
            self.assertNotIn("command_first_observed_motion_ms", out["metrics"])

    def test_latest_source(self):
        from vision_source import Frame, LatestFrameSource
        source = LatestFrameSource((Frame(i, None, i/30 + 1) for i in range(100)))
        source.thread.join(timeout=2)
        self.assertEqual([frame.index for frame in source], [99])
        self.assertEqual(source.dropped, 99)
        source.close()
        self.assertEqual(len(trace._rows), 100 if trace.enabled else 0)
        trace._rows.clear()
        import itertools
        trace._index = itertools.count()

    def test_replay(self):
        rows = replay()
        out = report(rows)
        self.assertFalse(trace.enabled)
        self.assertEqual(out["overrun_rate"], 1/6)
        for name, n in dict(repeat_frame=4, repeat_seq=3, skip_frame=2, skip_seq=1,
                            sent_without_receive=1, held=3, missing_feedback=1).items():
            self.assertEqual(out["counts"][name], n)
        m = out["metrics"]
        for p,v in zip(("p50","p95","p99"), (45,90,94)):
            self.assertAlmostEqual(m["local_capture_command_ms"][p], v)
        self.assertAlmostEqual(m["command_first_observed_motion_ms"]["p95"], 15)
        self.assertAlmostEqual(m["vision_ready_ms"]["p50"], 4)
        # Simulate a different sender clock. The controller already translated capture.
        rows = [r.copy() for r in rows]
        for row in rows:
            if row["event"] == "receive":
                row.update(transport="tcp", offset=500, error=.002)
            if row["event"] in ("send", "ready", "vision"):
                row["t"] += 500
                row["capture"] += 500
        m = report(rows)["metrics"]
        self.assertNotIn("local_capture_command_ms", m)
        self.assertAlmostEqual(m["tcp_upper_capture_command_ms"]["p95"],90)
        self.assertEqual(m["tcp_clock_error_ms"]["p99"],2)


if __name__ == "__main__":
    unittest.main()
