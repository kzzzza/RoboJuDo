"""V8 model selection and process routing without cameras or DDS participants."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_workstation_cli import load_script


@pytest.mark.parametrize("workstation", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_v8_routes_root_packets_and_optional_model(monkeypatch, tmp_path, workstation, override):
    name = "run_ufo_workstation_real" if workstation else "run_ufo_camera_demo"
    cli = load_script(name)
    args = [name, "--policy-version", "v8", "--no-preview", "--output", str(tmp_path)]
    selected = str(tmp_path / "my policies" / "A24.pt")
    if override:
        args += ["--policy-path", selected]
    if workstation:
        args += ["--net-if", "lo", "--sensor-clock", "dds-source"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    commands, checks = [], []

    def spawn(command, **kwargs):
        commands.append(command)
        assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
        if len(commands) == 1:
            assert "--emit-root" in command
            assert "--policy-path" not in command  # Only the control process loads the residual.
            Path(command[command.index("--ready-file") + 1]).write_text("{}")
            return SimpleNamespace(pid=100, poll=lambda: 0, returncode=0)
        expected = "g1_ufo_video_real_workstation_v8" if workstation else "g1_ufo_video_camera_v8"
        assert expected in command
        Path(command[command.index("--latent-socket") + 1]).touch()
        return SimpleNamespace(pid=101, poll=lambda: None, returncode=None)

    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    if workstation:
        monkeypatch.setattr(cli, "checked", lambda command, *_: checks.append(command))
        monkeypatch.setattr(cli, "stop", lambda _: None)
    else:
        monkeypatch.setattr(cli, "_stop", lambda _: None)
    cli.main()
    assert commands[0][commands[0].index("--variant") + 1] == "tcn-gru"
    assert "--ssh-target" not in commands[0]
    if override:
        assert commands[1][commands[1].index("--policy-path") + 1] == selected
    else:
        assert "--policy-path" not in commands[1]
    if workstation:
        check = checks[-1]
        assert check[1].endswith("check_ufo_v8.py") and "--read-only" in check
        assert check[check.index("--sensor-clock") + 1] == "dds-source"
        assert Path(check[check.index("--output") + 1]).name == "v8-preflight.json"
        if override:
            assert check[check.index("--policy-path") + 1] == selected
        else:
            assert "--policy-path" not in check


@pytest.mark.parametrize("script", ["run_ufo_camera_demo", "run_ufo_workstation_real"])
@pytest.mark.parametrize("version", ["m0"])
def test_non_v8_rejects_policy_override_before_process(monkeypatch, script, version):
    cli = load_script(script)
    args = [script, "--policy-version", version, "--policy-path", "A24.pt", "--no-preview"]
    if script == "run_ufo_workstation_real":
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("Unexpected process"))
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("script", ["run_ufo_camera_demo", "run_ufo_workstation_real"])
def test_v8_rejects_incompatible_visual_variant(monkeypatch, script):
    cli = load_script(script)
    args = [script, "--policy-version", "v8", "--variant", "tcn", "--no-preview"]
    if script == "run_ufo_workstation_real":
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("Unexpected process"))
    with pytest.raises(SystemExit):
        cli.main()


def test_runner_uses_configured_default_and_expands_selected_path(tmp_path):
    cli = load_script("run_pipeline")
    cfg = SimpleNamespace(
        pipeline_type="UfoV8Pipeline",
        policy=SimpleNamespace(policy_type="UfoV8Policy", policy_path="installed/C64.pt", model_dir=str(tmp_path)),
    )
    args = SimpleNamespace(latent_variant=None, policy_path=None)
    cli.configure_policy_options(cfg, args)
    assert cfg.policy.policy_path == "installed/C64.pt" and args.latent_variant == "tcn-gru"
    selected = tmp_path / "A36.pt"
    selected.touch()
    args.policy_path = str(selected)
    cli.configure_policy_options(cfg, args)
    assert cfg.policy.policy_path == str(selected.resolve())


@pytest.mark.parametrize("shortname", ["A48", "A48.pt"])
def test_runner_resolves_installed_policy_shortname(tmp_path, shortname):
    cli = load_script("run_pipeline")
    selected = tmp_path / "models/A48.pt"
    selected.parent.mkdir()
    selected.touch()
    cfg = SimpleNamespace(
        pipeline_type="UfoV8Pipeline",
        policy=SimpleNamespace(policy_type="UfoV8Policy", policy_path="installed/C64.pt", model_dir=str(tmp_path)),
    )
    cli.configure_policy_options(cfg, SimpleNamespace(latent_variant=None, policy_path=shortname))
    assert cfg.policy.policy_path == str(selected.resolve())


@pytest.mark.parametrize("pipeline", ["UfoM0Pipeline", "UfoAmoPipeline"])
def test_runner_rejects_override_for_other_pipeline(pipeline):
    cli = load_script("run_pipeline")
    cfg = SimpleNamespace(pipeline_type=pipeline, policy=SimpleNamespace(policy_type="UfoM0Policy", policy_path="unchanged"))
    args = SimpleNamespace(latent_variant=None, policy_path="A36.pt")
    with pytest.raises(ValueError, match="V8"):
        cli.configure_policy_options(cfg, args)
    assert cfg.policy.policy_path == "unchanged"


def test_runner_rejects_v8_incompatible_visual_variant():
    cli = load_script("run_pipeline")
    cfg = SimpleNamespace(pipeline_type="UfoV8Pipeline", policy=SimpleNamespace(policy_type="UfoV8Policy", policy_path="installed/C64.pt"))
    with pytest.raises(ValueError, match="root_quaternion"):
        cli.configure_policy_options(cfg, SimpleNamespace(latent_variant="tcn", policy_path=None))


@pytest.mark.parametrize("read_only,passed", [(False, True), (False, False), (True, True), (True, False)])
@pytest.mark.parametrize("latent_variant", ["tcn-gru", "tram"])
def test_v8_preflight_only_successful_readonly_writes_gate(monkeypatch, tmp_path, read_only, passed, latent_variant):
    import json

    cli = load_script("check_ufo_v8")
    gate = tmp_path / "real_readiness.json"
    output = tmp_path / "report.json"
    if read_only or not passed:
        gate.write_text("previous gate")
    monkeypatch.setattr(cli, "GATE_PATH", gate)
    selected = str(tmp_path / "A24.pt")
    args = ["preflight", "--seconds", "5", "--output", str(output), "--policy-path", selected]
    if latent_variant == "tram":
        args += ["--latent-variant", "tram"]
    if read_only:
        args += ["--read-only", "--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    calls = []

    def checks(seconds, net_if, policy_path, *, latent_variant, sensor_clock):
        calls.append((seconds, net_if, policy_path, latent_variant, sensor_clock))
        if not passed:
            raise RuntimeError("synthetic preflight failure")
        return dict(
            passed=True,
            protocol=cli.PROTOCOL,
            mode="read-only" if read_only else "synthetic",
            policy_identity={"policy_path": policy_path},
            net_if=net_if,
            hardware=dict(native_hz=1000, tick_unit_s=0.001, continuous_samples=True) if read_only else None,
            publisher_created=False,
            motion_mode_released=False,
            robot_actions=False,
        )

    monkeypatch.setattr(cli, "run_checks", checks)
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == (0 if passed else 1)
    assert calls == [(5.0, "lo" if read_only else None, selected, latent_variant, "tick")]
    report = json.loads(output.read_text())
    assert report["protocol"] == "ufo_v8_heading_v1"
    assert not report["publisher_created"] and not report["robot_actions"]
    assert gate.exists() == (read_only and passed)
    if gate.exists():
        assert json.loads(gate.read_text()) == report


@pytest.mark.parametrize("arguments", [["--seconds", "4"], ["--read-only"], ["--net-if", "lo"]])
def test_v8_preflight_requires_explicit_readonly_pair(monkeypatch, arguments):
    cli = load_script("check_ufo_v8")
    monkeypatch.setattr(sys, "argv", ["preflight", *arguments])
    monkeypatch.setattr(cli, "run_checks", lambda *_a: pytest.fail("Invalid args started preflight"))
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("initial_gc_enabled", [True, False])
def test_preflight_restores_gc_state_after_sensor_start_failure(monkeypatch, initial_gc_enabled):
    import gc

    cli = load_script("check_ufo_v8")
    original_gc_enabled = gc.isenabled()
    names = cli.G1_29DoF().joint_names
    policy = SimpleNamespace(manifest={"joint_names": names}, get_action=lambda _: None)
    closed = []
    monkeypatch.setattr(cli, "UfoV8Policy", lambda _: policy)
    monkeypatch.setattr(cli, "policy_identity", lambda *_: {})
    monkeypatch.setattr(cli, "load_root_head", lambda *_: None)
    monkeypatch.setattr(cli, "pin_cpu", lambda *_: None)
    monkeypatch.setattr(cli, "actor_worker_cpu", lambda *_: None)
    monkeypatch.setattr(cli, "EstimatorProcess", lambda *_a, **_k: SimpleNamespace(close=lambda: closed.append(True)))

    def fail_start():
        assert not gc.isenabled()
        raise RuntimeError("sensor startup failed")

    monkeypatch.setattr(cli.threading, "Thread", lambda **_: SimpleNamespace(start=fail_start, join=lambda **_: None))
    try:
        (gc.enable if initial_gc_enabled else gc.disable)()
        with pytest.raises(RuntimeError, match="sensor startup failed"):
            cli.run_checks(seconds=5)
        assert gc.isenabled() == initial_gc_enabled
        assert closed == [True]
    finally:
        (gc.enable if original_gc_enabled else gc.disable)()


@pytest.mark.parametrize("error", [
    "V8 preflight estimator data stale: 0.1647s",
    "V8 sensor processing backlog exceeded 150ms (samples=10)",
    "V8 raw sensor buffer overflow (capacity=512)",
    "G1 lowstate stale: 0.210s > 0.200s",
])
def test_startup_retries_transient_timing_with_full_checks(monkeypatch, error):
    cli = load_script("check_ufo_v8")
    calls = []

    def check(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 1:
            raise RuntimeError(error)
        return dict(passed=True, protocol=cli.PROTOCOL, checked_at=123.0)

    monkeypatch.setattr(cli, "run_checks", check)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    report = cli.run_startup_checks(10, "lo", "C64.pt", latent_variant="tcn-gru", sensor_clock="dds-source")
    assert report["passed"] and report["checked_at"] == 123.0
    assert len(calls) == 2 and calls[0] == calls[1]
    assert [item["passed"] for item in report["startup_attempts"]] == [False, True]
    assert report["startup_attempts"][0]["error"] == error


@pytest.mark.parametrize("error", [
    "CRC error in G1 lowstate: tick=123",
    "G1 lowstate DDS publisher changed",
    "V8 policy was trained with an incompatible frozen Actor",
    "V8 current-epoch stationary calibration incomplete",
])
def test_startup_does_not_retry_integrity_model_or_calibration_errors(monkeypatch, error):
    cli = load_script("check_ufo_v8")
    calls = []

    def check(*args, **kwargs):
        calls.append(True)
        raise RuntimeError(error)

    monkeypatch.setattr(cli, "run_checks", check)
    monkeypatch.setattr(cli.time, "sleep", lambda _: pytest.fail("Unexpected retry"))
    report = cli.run_startup_checks(10, "lo", None, latent_variant="tcn-gru", sensor_clock="dds-source")
    assert not report["passed"] and len(calls) == 1
    assert report["error"] == error


def test_persistent_timing_failure_stops_after_three_checks_without_gate(monkeypatch, tmp_path):
    cli = load_script("check_ufo_v8")
    gate, output = tmp_path / "gate.json", tmp_path / "report.json"
    gate.write_text("old readiness")
    monkeypatch.setattr(cli, "GATE_PATH", gate)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    calls = []

    def check(*args, **kwargs):
        assert not gate.exists()
        calls.append(True)
        raise RuntimeError("V8 preflight estimator data stale: 0.1647s")

    monkeypatch.setattr(cli, "run_checks", check)
    monkeypatch.setattr(sys, "argv", ["preflight", "--net-if", "lo", "--read-only", "--output", str(output)])
    with pytest.raises(SystemExit) as exited:
        cli.main()
    assert exited.value.code == 1
    assert len(calls) == 3 and not gate.exists()
    import json

    report = json.loads(output.read_text())
    assert len(report["startup_attempts"]) == 3 and not report["passed"]
    assert not report["publisher_created"] and not report["robot_actions"]


def test_failed_timing_budget_is_remeasured_instead_of_marked_passed(monkeypatch):
    cli = load_script("check_ufo_v8")
    reports = iter([
        dict(passed=False, timing=dict(estimator_compute_p99_s=.001, control_compute_p99_s=.025,
                                      estimate_age_max_s=.03, estimate_timeout_s=.15)),
        dict(passed=True, timing=dict(estimator_compute_p99_s=.001, control_compute_p99_s=.01,
                                     estimate_age_max_s=.03, estimate_timeout_s=.15)),
    ])
    monkeypatch.setattr(cli, "run_checks", lambda *_a, **_k: next(reports))
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    report = cli.run_startup_checks(10, "lo", None, latent_variant="tcn-gru", sensor_clock="dds-source")
    assert report["passed"] and report["timing"]["control_compute_p99_s"] == .01
    assert "control P99" in report["startup_attempts"][0]["error"]
