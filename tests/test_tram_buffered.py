"""Integration checks against the installed, unmodified supplier filters."""

import json
from pathlib import Path

import numpy as np
import pytest

from robojudo.video.tram_buffered import BufferedTramPose

ROOT = Path(__file__).resolve().parents[1] / ".local/ufo_tram"
pytestmark = pytest.mark.skipif(not (ROOT / "SHA256.json").exists(), reason="TRAM assets not installed")


def pose():
    contract = json.loads((ROOT / "control/models/contract.json").read_text())
    q = [contract["default_joint_angles"][n] for n in contract["joint_names"]]
    return np.r_[[0, 0, 0.8, 0, 0, 0, 1], q].astype(float)


def test_uniform_input_matches_supplier_centered_chain():
    adapter = BufferedTramPose(ROOT)
    direct = BufferedTramPose(ROOT)
    got, expected = [], []
    probability = np.ones(6) * 0.95
    for i in range(100):
        p = pose()
        p[7] += 0.01 * np.sin(i * 0.1)
        timestamp = 1000 + i / 30
        got.extend(adapter.push(p, timestamp, probability, [0, 0]))
        expected.extend(direct._push_uniform(p, timestamp, probability, [0, 0]))
        if i < 20:
            assert not got  # Centered stage waits for the full initial window.
    assert len(got) == len(expected) > 80
    for a, b in zip(got, expected, strict=True):
        assert a.timestamp_s == pytest.approx(b.timestamp_s)
        np.testing.assert_allclose(a.pose, b.pose, atol=1e-6)
        np.testing.assert_allclose(a.z, b.z, atol=1e-5)
    np.testing.assert_allclose(np.diff([c.timestamp_s for c in got]), 0.02, atol=1e-10)
    assert timestamp - got[-1].timestamp_s >= 0.7


def test_irregular_camera_clock_keeps_uniform_reference_time_and_rejects_gap():
    adapter = BufferedTramPose(ROOT)
    results = []
    timestamp = 2000.0
    for i in range(55):
        timestamp += [0.08, 0.1, 0.12][i % 3]
        results.extend(adapter.push(pose(), timestamp, np.ones(6), [0, 0]))
    assert len(results) > 150
    np.testing.assert_allclose(np.diff([c.timestamp_s for c in results]), 0.02, atol=1e-10)
    np.testing.assert_allclose([np.linalg.norm(c.z) for c in results], 16, atol=1e-4)
    with pytest.raises(ValueError, match="discontinuity"):
        adapter.push(pose(), timestamp + 2.1, np.ones(6), [0, 0])
