"""C_full4 deployment against the unmodified source-checkpoint reference."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from test_ufo_v8_policy import reference
from test_workstation_cli import load_script

from robojudo.config.config_manager import ConfigManager
from robojudo.deploy.models import CONTROL_MODELS, configure_policy_options, validate_reference
from robojudo.estimation import v8_math
from robojudo.pipeline.ufo_c_full4_pipeline import UfoCFull4Pipeline
from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy, ZCorrection
from robojudo.video import c_full4_assets as assets

torch.set_num_threads(1)
ASSETS = pytest.mark.skipif(not assets.DEFAULT_POLICY.exists(), reason="Install C_full4 source bundle")


def config(real=False):
    return ConfigManager("g1_ufo_video_" + ("real_workstation" if real else "camera") + "_c_full4").get_cfg()


@pytest.fixture(scope="module")
def source():
    if not assets.DEFAULT_POLICY.exists():
        pytest.skip("Install C_full4 source bundle")
    assets.verify_c_full4()
    spec = importlib.util.spec_from_file_location("_c_full4_reference", assets.MODEL_DIR / "example_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@ASSETS
def test_selected_checkpoint_loads_without_unsafe_pickle_and_rejects_changed_file(tmp_path):
    checkpoint = assets.load_checkpoint(assets.DEFAULT_POLICY)
    assert checkpoint["state"]["step"] == 16000
    wrong = tmp_path / "wrong.pt"
    wrong.write_bytes(b"not a selected16000 checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.load_checkpoint(wrong)


@ASSETS
@pytest.mark.parametrize("field", ["stiffness", "damping", "effort_limits", "names", "default"])
def test_contract_rejects_configuration_drift(field):
    cfg = config().policy
    if field in ("stiffness", "damping"):
        getattr(cfg.action_dof, field)[0] += 1
    elif field == "effort_limits":
        cfg.effort_limits[0] += 1
    elif field == "names":
        cfg.action_dof.joint_names[0] = "wrong_joint"
    else:
        cfg.action_dof.default_pos[0] += 0.1
    with pytest.raises(ValueError):
        UfoCFull4Policy(cfg)


@ASSETS
def test_full_sensor_history_correction_actor_and_actual_targets_match_author(source, tmp_path):
    policy = UfoCFull4Policy(config().policy)
    checkpoint = assets.load_checkpoint(assets.DEFAULT_POLICY)
    # The vendor example requests pickle mode. Supply already safely decoded data instead.
    with patch.object(source.torch, "load", return_value=checkpoint):
        expected = source.SourceCheckpointController(assets.DEFAULT_POLICY, assets.MODEL_DIR / "models/ufo_policy.onnx")
    force = np.array([0.1, -0.2, 9.807], np.float32)
    bias = np.array([0.001, -0.002, 0.003], np.float32)
    expected.reset(force, gyro_bias=bias)
    qhat = v8_math.stationary_initialization(torch.from_numpy(force)[None])
    policy.anchor(None, reference(yaw=2.9))
    rng = np.random.default_rng(16000)
    max_error = dict(local=0.0, corrected_z=0.0, raw_action=0.0, target=0.0, ahrs=0.0)
    for step in range(60):
        for _tick in range(4):
            gyro = np.array([0.02 * np.sin(step * 0.1), -0.03, 0.1], np.float32)
            measured_force = force + rng.normal(0, 0.01, 3).astype(np.float32)
            expected.imu_tick(gyro, measured_force)
            qhat = v8_math.ahrs(qhat, torch.from_numpy(gyro - bias)[None], torch.from_numpy(measured_force)[None])
        torch.testing.assert_close(qhat, expected.orientation, atol=0, rtol=0)
        q = policy.default_pos.astype(np.float32) + rng.normal(0, 0.01, 29).astype(np.float32)
        dq = rng.normal(0, 0.02, 29).astype(np.float32)
        z = rng.normal(size=256).astype(np.float32)
        z *= 16 / np.linalg.norm(z)
        frame = step // 2
        command = frame * 0.04
        policy.update_sensor(dict(ready=True, R=v8_math.matrix(qhat)[0].numpy(), q=q, dq=dq, omega=gyro - bias))
        obs, extras = policy.get_observation(None, {"LatentCtrl": reference(frame, 2.9 + command, z=z)})
        before = policy.last_action.copy()
        out = expected.step(q, dq, z, command)
        target = policy.default_pos + policy.get_action(obs)
        for key, actual, wanted, tolerance in [
            ("local", obs[:465], out["local_obs"], 5e-7),
            ("corrected_z", policy.last_corrected_z, out["z_corrected"], 2e-6),
            ("raw_action", policy.last_raw_action, out["actor_raw"], 4e-6),
            ("target", target, out["pd_position_target_rad"], 5e-6),
        ]:
            max_error[key] = max(max_error[key], float(np.max(np.abs(actual - wanted))))
            np.testing.assert_allclose(actual, wanted, atol=tolerance, rtol=1e-5)
        assert extras["command_yaw_rad"] == pytest.approx(command, abs=1e-8)
        assert np.linalg.norm(policy.last_corrected_z) == pytest.approx(16, abs=5e-6)
        np.testing.assert_array_equal(policy.last_action, before)
        for key in policy.history:
            np.testing.assert_allclose(np.asarray(policy.history[key]), expected.history[key][0], atol=5e-7)
        # Blended/clamped final send, and failed sends: both must feed actual history.
        if step % 5 != 0:
            sent = 0.7 * q + 0.3 * target
            policy.record_applied(sent)
        expected.feedback_executed_action(policy.last_action)
    assert policy.correction_fallback_count == 0
    report = {
        "passed": True,
        "steps": 60,
        "imu_ticks": 240,
        "max_abs_error": max_error,
        "checkpoint_sha256": policy.policy_sha256,
        "robot_actions": False,
    }
    (tmp_path / "parity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def test_near_zero_correction_falls_back_to_original_z():
    model = ZCorrection().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.net[-1].bias[0] = -16
        z = torch.zeros(1, 256)
        z[0, 0] = 16
        actual = model(torch.zeros(1, 465), z, torch.zeros(1), torch.zeros(1))
    torch.testing.assert_close(actual, z, rtol=0, atol=0)
    assert int(model.fallback_count) == 1


@ASSETS
def test_nan_output_rejected_and_action_is_clipped_once():
    policy = UfoCFull4Policy(config().policy)
    obs = np.zeros(721, np.float32)
    obs[465] = 16
    for value in [-2.0, 2.0]:
        policy.actor = SimpleNamespace(run=lambda *_, value=value: [np.full((1, 29), value, np.float32)])
        np.testing.assert_allclose(policy.get_action(obs), np.sign(value) * 5 * policy.target_scale)
        np.testing.assert_array_equal(policy.last_action, np.zeros(29))
    policy.actor = SimpleNamespace(run=lambda *_: [np.full((1, 29), np.nan, np.float32)])
    with pytest.raises(ValueError, match="Actor output"):
        policy.get_action(obs)


@ASSETS
def test_real_gate_is_model_specific_and_uses_verified_clock(tmp_path):
    cfg = config(real=True)
    assert cfg.real_readiness_file.endswith("ufo_c_full4/real_readiness.json")
    cfg.real_readiness_file = str(tmp_path / "gate.json")
    gate = dict(
        passed=True,
        mode="read-only",
        protocol=assets.PROTOCOL,
        net_if=cfg.env.unitree.net_if,
        policy_identity=assets.policy_identity(),
        checked_at=time.time(),
        hardware=dict(sensor_clock="dds-source", source_clock_verified=True, continuous_samples=True),
    )
    instance = UfoCFull4Pipeline.__new__(UfoCFull4Pipeline)
    Path(cfg.real_readiness_file).write_text(json.dumps(gate))
    instance._check_real_gate(cfg)
    assert cfg.env.sensor_clock == "dds-source"
    for key, value in [
        ("protocol", "ufo_v8_heading_v1"),
        ("policy_identity", {}),
        ("checked_at", 0),
        ("mode", "synthetic"),
    ]:
        Path(cfg.real_readiness_file).write_text(json.dumps({**gate, key: value}))
        with pytest.raises(ValueError):
            instance._check_real_gate(cfg)


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("variant", ["tcn-gru", "tram"])
def test_launchers_route_c_full4_and_same_frame_root(monkeypatch, tmp_path, real, variant):
    cli = load_script("run_ufo_workstation_real" if real else "run_ufo_camera_demo")
    args = ["runner", "--policy-version", "c-full4", "--variant", variant, "--no-preview", "--output", str(tmp_path)]
    if real:
        args += ["--net-if", "lo", "--sensor-clock", "dds-source"]
    if variant == "tram":
        args += ["--tram-extrinsics", "auto-fixed"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    commands, checks = [], []

    def spawn(command, **kwargs):
        commands.append(command)
        if "--ready-file" in command:
            Path(command[command.index("--ready-file") + 1]).write_text("{}")
            return SimpleNamespace(pid=100, poll=lambda: 0, returncode=0)
        Path(command[command.index("--latent-socket") + 1]).touch()
        return SimpleNamespace(pid=101, poll=lambda: None, returncode=None)

    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    if real:
        monkeypatch.setattr(cli, "checked", lambda command, *_: checks.append(command))
        monkeypatch.setattr(cli, "stop", lambda _: None)
    else:
        monkeypatch.setattr(cli, "_stop", lambda _: None)
    cli.main()
    assert "--emit-root" in commands[0]
    assert commands[0][commands[0].index("--variant") + 1] == variant
    assert config(real).pipeline_type == "UfoCFull4Pipeline"
    assert ("g1_ufo_video_real_workstation_c_full4" if real else "g1_ufo_video_camera_c_full4") in commands[1]
    if real:
        assert checks[-1][1].endswith("check_ufo_c_full4.py")
        assert "--read-only" in checks[-1] and "dds-source" in checks[-1]
        assert Path(checks[-1][checks[-1].index("--output") + 1]).name == "c-full4-preflight.json"


def test_no_root_frontend_rejected_and_default_is_tcn_gru():
    model = CONTROL_MODELS["c-full4"]
    with pytest.raises(ValueError, match="root_quaternion"):
        validate_reference(model, "tcn")
    cfg = config()
    args = SimpleNamespace(latent_variant=None, policy_path=None)
    configure_policy_options(cfg, args)
    assert args.latent_variant == "tcn-gru"


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("real", [False, True])
def test_preflight_writes_only_c_full4_readonly_gate(monkeypatch, tmp_path, real, passed):
    from robojudo.deploy import heading_preflight as cli

    monkeypatch.setattr(assets, "MODEL_DIR", tmp_path)
    other_gate = tmp_path / "v8_gate.json"
    other_gate.write_text("unchanged")
    monkeypatch.setattr(cli, "GATE_PATH", other_gate)
    output = tmp_path / "result.json"
    args = ["check", "--seconds", "5", "--output", str(output)]
    if real:
        args += ["--read-only", "--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)

    def check(*args, **kwargs):
        assert kwargs["policy_version"] == "c-full4"
        return dict(
            passed=passed,
            protocol=assets.PROTOCOL,
            mode="read-only" if real else "synthetic",
            net_if="lo" if real else None,
            hardware=dict(native_hz=1000, tick_unit_s=0.001, continuous_samples=True),
        )

    monkeypatch.setattr(cli, "run_checks", check)
    with pytest.raises(SystemExit) as exited:
        cli.main(policy_version="c-full4")
    assert exited.value.code == (0 if passed else 1)
    assert (tmp_path / "real_readiness.json").exists() == (real and passed)
    assert other_gate.read_text() == "unchanged"


def test_c_full4_preflight_retries_its_own_timing_error(monkeypatch):
    from robojudo.deploy import heading_preflight as cli

    calls = []

    def check(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("c-full4 preflight estimator data stale: 0.1647s")
        return dict(passed=True, protocol=assets.PROTOCOL)

    monkeypatch.setattr(cli, "run_checks", check)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    report = cli.run_startup_checks(5, None, None, latent_variant="tram", sensor_clock="tick", policy_version="c-full4")
    assert report["passed"] and len(calls) == 2
    assert all(call["policy_version"] == "c-full4" for call in calls)
    assert report["startup_attempts"][0]["retryable_timing_failure"]


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("variant", ["tram", "tcn-gru"])
@pytest.mark.parametrize("age", [0.199, 0.221, 0.237, 0.299, 0.301])
def test_camera_visual_age_budget_reaches_pipeline_without_changing_real(monkeypatch, real, variant, age):
    from robojudo.controller.latent_ctrl import LatentCtrl

    cfg = config(real)
    ctrl_cfg = cfg.ctrl[-1]
    ctrl_cfg.variant = variant
    now = 10.0
    # Transport is already polled; exercise the actual age/idle and root-validity logic.
    controller = SimpleNamespace(
        zs=None,
        tcp_receiver=None,
        _poll_socket=lambda: None,
        cfg_ctrl=ctrl_cfg,
        z=np.r_[16.0, np.zeros(255)].astype(np.float32),
        capture_time=now - age,
        received_time=now - 0.1,
        produced_time=now - 0.1,
        frame_id=1,
        source_frame_id=1,
        sample_time=0.0,
        source_session=1,
        ended=False,
        person_lost=False,
        root_position=np.zeros(3),
        root_quaternion=np.array([1.0, 0, 0, 0]),
    )
    monkeypatch.setattr("robojudo.controller.latent_ctrl.time.monotonic", lambda: now)
    source = LatentCtrl.get_data(controller)
    pipeline = UfoCFull4Pipeline.__new__(UfoCFull4Pipeline)
    pipeline.cfg = cfg
    pipeline._clock = lambda: now
    pipeline.real_state = "SETTLING"
    pipeline._calibration_visual_session = 1
    pipeline.policy = SimpleNamespace(policy=SimpleNamespace(alignment=None))
    expected = age <= (0.2 if real else 0.3)
    assert source["valid"] == expected
    assert pipeline._valid_source(source) == expected
    if not expected:
        assert source["z"] is None and source["root_quaternion"] is None
    # Even a young capture is invalid if no packet has arrived within the idle budget.
    controller.capture_time = now - 0.1
    controller.received_time = now - (0.201 if real else 0.301)
    assert not LatentCtrl.get_data(controller)["valid"]


def test_other_heading_configs_keep_existing_visual_budget():
    for name in ["g1_ufo_video_camera_v8", "g1_ufo_video_real_workstation_v8", "g1_ufo_video_real_workstation_c_full4"]:
        cfg = ConfigManager(name).get_cfg()
        assert cfg.visual_timeout_s == cfg.ctrl[-1].stale_seconds == cfg.ctrl[-1].max_age_seconds == 0.2
