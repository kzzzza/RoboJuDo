"""Opt-in paced model/transport tests; all DDS restricted by the helper to lo/121."""

import os

import pytest
from test_ufo_amo_integration import run_helper

from robojudo.video.model_assets import V7_DIR

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBOJUDO_V7_INTEGRATION") != "1" or not (V7_DIR / "actor.pt").exists(),
    reason="Set ROBOJUDO_V7_INTEGRATION=1 with project models and local IPC enabled",
)


def test_v7_mujoco_calibration_switch_and_stop(tmp_path):
    report = run_helper("ufo_v7_sim.py", tmp_path / "sim.json", 60)
    assert report["passed"] and not report["robot_connected"]
    assert report["estimate_age_max_s"] <= 0.02
    assert report["v7"]["calibration_epoch"] == 1


def test_v7_isolated_dds(tmp_path):
    report = run_helper("ufo_v7_dds.py", tmp_path / "dds.json", 60)
    assert report["passed"] and report["domain"] == 121 and report["net_if"] == "lo"
    assert report["peer"]["bad_crc"] == report["peer"]["bad_fields"] == 0
    assert report["control"]["fault_stopped"]
