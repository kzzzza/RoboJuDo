"""Manual heading compensation: input debouncing, model features and lifecycle."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robojudo.pipeline.ufo_yaw_trim import ManualYawTrimInput
from robojudo.policy.ufo_c_full4_policy import ZCorrection
from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy
from test_ufo_amo import cycle, run_for
from test_ufo_heading_state import pipeline, tracking  # noqa: F401


def keyboard(*events):
    return {"KeyboardCtrl": {"keyboard_event": [dict(name=k, pressed=p) for k, p in events]}}


def test_key_taps_holds_repeats_and_inactive_input():
    trim = ManualYawTrimInput()
    def poll(*events, active=True):
        return trim.poll(keyboard(*events), active=active, remote=False)
    assert poll(("]", True), ("]", False)) == 1
    assert poll(("[", True), ("[", False)) == -1
    assert poll(("]", True), ("]", True)) == 1
    assert poll(("]", True)) == 0
    assert poll(("]", False), ("]", True)) == 1
    assert poll(("]", False), ("[", True), active=False) == 0
    assert poll(("[", True)) == 0  # held from outside TRACKING
    assert poll(("[", False), ("[", True), ("[", False)) == -1
    assert poll(("]", True), ("]", False), ("]", True), ("]", False)) == 2
    assert poll(("a", True), ("j", True), ("key.space", True)) == 0


def test_stick_requires_center_and_one_excursion_per_step():
    trim = ManualYawTrimInput()
    def poll(value, active=True):
        return trim.poll({"UnitreeCtrl": {"axes": {"RightX": value}}}, active=active, remote=True)
    assert poll(1, active=False) == 0
    assert poll(1) == 0  # entry with tilted stick cannot trim
    assert poll(0) == 0
    assert poll(.49) == 0
    assert poll(.5) == 1
    assert poll(.9) == 0
    assert poll(-1) == 0  # requires an actual center sample
    assert poll(.21) == 0
    assert poll(1) == 0
    assert poll(.2) == 0
    assert poll(-.5) == -1
    assert poll(0, active=False) == 0
    assert poll(-1) == 0
    with pytest.raises(ValueError, match="Nonfinite"):
        poll(float("nan"))


@pytest.mark.parametrize("factory", [ZCorrection])
def test_fix_changes_error_features_only_and_zero_is_identical(factory):
    torch.manual_seed(7)
    net = factory().eval()
    local, z = torch.randn(1, 465), torch.randn(1, 256)
    estimate, command = torch.tensor([.3]), torch.tensor([.6])
    inputs = []
    handle = net.net[0].register_forward_pre_hook(lambda _m, args: inputs.append(args[0].clone()))
    with torch.inference_mode():
        baseline = net(local, z, estimate, command)
        zero = net(local, z, estimate, command, 0.)
        fixed = net(local, z, estimate, command, torch.tensor([np.deg2rad(5)], dtype=torch.float32))
    handle.remove()
    torch.testing.assert_close(zero, baseline, atol=0, rtol=0)
    torch.testing.assert_close(inputs[2][:, :721], inputs[0][:, :721], atol=0, rtol=0)
    torch.testing.assert_close(inputs[2][:, -2:], inputs[0][:, -2:], atol=0, rtol=0)
    error = command - estimate - np.deg2rad(5)
    torch.testing.assert_close(inputs[2][:, -4:-2], torch.stack((error.sin(), error.cos()), -1))
    assert not torch.equal(fixed, baseline)


def test_policy_metrics_sign_and_calibration_reset():
    from robojudo.policy.yaw_blend import YawBlend
    policy = UfoCFull4Policy.__new__(UfoCFull4Policy)
    policy.yaw_blend = YawBlend("full")
    policy.reset()
    policy.estimated_yaw = np.deg2rad(10)
    policy.adjust_yaw_fix(np.deg2rad(-10))
    assert policy.yaw_metrics()["yaw_error_rad"] == pytest.approx(0.)
    assert policy.yaw_metrics()["raw_yaw_error_rad"] == pytest.approx(-np.deg2rad(10))
    with pytest.raises(ValueError):
        policy.adjust_yaw_fix(float("nan"))
    assert policy.fix_yaw == pytest.approx(-np.deg2rad(10))
    policy.anchor(None, dict(session_id=1, frame_id=1, sample_time=0., root_quaternion=[1., 0., 0., 0.]))
    assert policy.fix_yaw == 0


def test_remote_trim_reaches_network_and_logs_then_recalibrates(pipeline):
    p = pipeline
    tracking(p)
    policy = p.policy.policy
    network = policy.correction
    calls = []
    hook = network.register_forward_pre_hook(lambda _m, args: calls.append(args))
    cycle(p)  # center in TRACKING
    p.test_controls.axes["RightX"] = 1.
    cycle(p)
    hook.remove()
    step = np.deg2rad(5)
    assert p.real_state == "TRACKING"
    assert policy.fix_yaw == pytest.approx(step)
    assert float(calls[-1][4]) == pytest.approx(step)
    assert p.video_metrics[-1]["fix_yaw_rad"] == pytest.approx(step)
    assert p.video_metrics[-1]["yaw_error_rad"] == pytest.approx(-step)
    assert p.video_metrics[-1]["raw_yaw_error_rad"] == pytest.approx(0.)
    assert p.metrics()["fix_yaw_rad"] == pytest.approx(step)
    assert any(e.get("event") == "manual_yaw_fix" for e in p.events)
    for _ in range(3):
        cycle(p)
    assert policy.fix_yaw == pytest.approx(step)
    p.test_controls.axes["RightX"] = 0.
    cycle(p)
    p.test_controls.axes["RightX"] = -1.
    cycle(p)
    assert policy.fix_yaw == pytest.approx(0.)
    p.test_controls.axes["RightX"] = 0.
    cycle(p)
    p.test_controls.axes["RightX"] = 1.
    cycle(p)
    assert policy.fix_yaw == pytest.approx(step)
    cycle(p, {"Y": True})
    assert p.real_state == "TO_AMO"
    p.test_controls.axes["RightX"] = 0.
    run_for(p, .52)
    p.estimator.ready = False
    cycle(p, {"B": True})
    run_for(p, .52)
    assert p.real_state == "CALIBRATING"
    p.estimator.ready = True
    cycle(p)
    assert policy.fix_yaw == 0


@pytest.mark.parametrize("button, state", [("Y", "TO_AMO"), ("X", "TO_AMO"), ("R2", "STOPPED")])
def test_exit_and_stop_take_priority_over_trim(pipeline, button, state):
    p = pipeline
    tracking(p)
    cycle(p)
    p.test_controls.axes["RightX"] = 1.
    cycle(p, {button: True})
    assert p.real_state == state
    assert p.policy.policy.fix_yaw == 0


def test_keyboard_pipeline_route_updates_overlay_and_does_not_use_walk_keys(pipeline, monkeypatch):
    p = pipeline
    tracking(p)
    # Keep the transport-free environment but route input through desktop keyboard.
    original = p.test_controls.get_ctrl_data
    events = []
    def controls(data):
        ctrl = original(data)
        del ctrl["UnitreeCtrl"]
        ctrl.update(keyboard(*events))
        return ctrl
    monkeypatch.setattr(p.test_controls, "get_ctrl_data", controls)
    monkeypatch.setattr(p, "_real_mode", False)
    monkeypatch.setattr(p, "_sim_anchor", np.zeros(7), raising=False)
    monkeypatch.setattr(p, "_sim_supported", False, raising=False)
    monkeypatch.setattr(p.env, "viewer", SimpleNamespace(), raising=False)
    events[:] = [("[", True), ("[", False)]
    cycle(p)
    assert p.policy.policy.fix_yaw == pytest.approx(-np.deg2rad(5))
    assert "fix_yaw=-5 deg" in p.env.viewer.control_status[1]
    events[:] = [("j", True), ("l", True)]
    cycle(p)
    assert p.policy.policy.fix_yaw == pytest.approx(-np.deg2rad(5))
