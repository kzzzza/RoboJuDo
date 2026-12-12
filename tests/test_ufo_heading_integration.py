"""Real SDK messages only over isolated lo/domain 121; never a robot endpoint."""
from test_ufo_amo_integration import run_helper


def test_heading_headless_simulation(tmp_path):
    result = run_helper("ufo_heading_sim.py", tmp_path / "simulation.json", 60)
    assert result["passed"] and not result["robot_connected"]


def test_heading_isolated_dds(tmp_path):
    result = run_helper("ufo_heading_dds.py", tmp_path / "dds.json", 90)
    assert result["passed"] and not result["robot_connected"]
