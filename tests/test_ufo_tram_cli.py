"""Route calibrated TRAM through both launchers without opening a device."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_workstation_cli import ROOT, load_script


@pytest.mark.parametrize("script", ["run_ufo_camera_demo", "run_ufo_workstation_real"])
@pytest.mark.parametrize("policy", ["m0", "v8"])
@pytest.mark.parametrize("extrinsics", ["static", "online-fixed", "auto-fixed"])
def test_tram_routes_to_sim_and_workstation(monkeypatch, tmp_path, script, policy, extrinsics):
    cli = load_script(script)
    workstation = script == "run_ufo_workstation_real"
    calibration = tmp_path / "camera calibration.npz"
    calibration.touch()
    backward_model = tmp_path / "backward encoder.onnx"
    backward_model.touch()
    args = [
        script,
        "--policy-version",
        policy,
        "--variant",
        "tram",
        "--no-preview",
        "--output",
        str(tmp_path),
        "--tram-b-model",
        str(backward_model),
        "--camera-backend",
        "opencv" if extrinsics == "auto-fixed" else "k4a",
        "--camera-rotate",
        "0" if extrinsics == "online-fixed" else "90",
        "--tram-extrinsics",
        extrinsics,
    ]
    if extrinsics != "auto-fixed":
        args += ["--tram-calibration", str(calibration)]
    if workstation:
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    commands, checks = [], []

    def spawn(command, **_kwargs):
        commands.append(command)
        if "--latent-socket" in command:
            Path(command[command.index("--latent-socket") + 1]).touch()
            return SimpleNamespace(pid=100, poll=lambda: None, returncode=None)
        if "--ready-file" in command:
            Path(command[command.index("--ready-file") + 1]).write_text("{}")
        return SimpleNamespace(pid=101, poll=lambda: 0, returncode=0)

    def check_vision_options(command):
        assert command[command.index("--variant") + 1] == "tram"
        if extrinsics == "auto-fixed":
            assert "--tram-calibration" not in command
        else:
            assert command[command.index("--tram-calibration") + 1] == str(calibration)
        assert command[command.index("--tram-dir") + 1] == str(ROOT / ".local/ufo_tram")
        assert command[command.index("--tram-b-model") + 1] == str(backward_model)
        assert command[command.index("--camera-backend") + 1] == ("opencv" if extrinsics == "auto-fixed" else "k4a")
        assert command[command.index("--camera-rotate") + 1] == ("0" if extrinsics == "online-fixed" else "90")
        assert command[command.index("--tram-extrinsics") + 1] == extrinsics
        assert ("--emit-root" in command) == (policy == "v8")

    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    monkeypatch.setattr(cli, "stop" if workstation else "_stop", lambda _process: None)
    if workstation:
        monkeypatch.setattr(cli, "checked", lambda command, *_: checks.append(command))
    cli.main()

    assert len(commands) == 2
    control, vision = commands if policy == "m0" else commands[::-1]
    config = "g1_ufo_video_real_workstation" if workstation else "g1_ufo_video_camera"
    assert control[control.index("-c") + 1] == config + ("_v8" if policy == "v8" else "")
    assert control[control.index("--latent-variant") + 1] == "tram"
    assert not any(flag.startswith("--tram-") for flag in control)
    check_vision_options(vision)
    if workstation:
        assert all("--verify" not in command for command in checks)
        vision_check = next(command for command in checks if "--check-runtime" in command)
        check_vision_options(vision_check)
        assert "--read-only" in checks[-1]
        assert checks[-1][checks[-1].index("--latent-variant") + 1] == "tram"


@pytest.mark.parametrize("script", ["run_ufo_camera_demo", "run_ufo_workstation_real", "run_ufo_video_source"])
def test_online_extrinsics_rejects_rotated_input_before_loading_models(monkeypatch, script, capsys):
    cli = load_script(script)
    args = [script, "--variant", "tram", "--camera", "0", "--camera-backend", "k4a",
            "--camera-rotate", "90", "--tram-extrinsics", "online-fixed"]
    if script == "run_ufo_workstation_real":
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "online-fixed requires" in capsys.readouterr().err


@pytest.mark.parametrize("script", ["run_ufo_camera_demo", "run_ufo_workstation_real"])
@pytest.mark.parametrize("issue", ["missing_calibration", "absent_file", "v7"])
def test_tram_rejects_invalid_launch_before_subprocesses(monkeypatch, tmp_path, capsys, script, issue):
    cli = load_script(script)
    args = [script, "--variant", "tram", "--no-preview", "--output", str(tmp_path)]
    expected = "requires --tram-calibration"
    if issue == "absent_file":
        args += ["--tram-calibration", str(tmp_path / "missing.npz")]
        expected = "calibration file does not exist"
    elif issue == "v7":
        args += ["--policy-version", "v7"]
        expected = "invalid choice"
    if script == "run_ufo_workstation_real":
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("Unexpected subprocess"))
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("pipeline", ["UfoM0Pipeline", "UfoV8Pipeline"])
def test_control_runner_validates_tram_policy_pair(pipeline):
    cli = load_script("run_pipeline")
    cfg = SimpleNamespace(pipeline_type=pipeline, policy=SimpleNamespace(policy_type=pipeline.replace("Pipeline", "Policy")))
    args = SimpleNamespace(latent_variant="tram", policy_path=None)
    cli.configure_policy_options(cfg, args)
    assert args.latent_variant == "tram"


@pytest.mark.parametrize('script', ['run_ufo_camera_demo', 'run_ufo_workstation_real', 'run_ufo_video_source'])
def test_auto_fixed_rejects_conflicting_calibration_before_any_launch(monkeypatch, script, capsys):
    cli = load_script(script)
    args = [script, '--variant', 'tram', '--camera', '0', '--camera-backend', 'opencv',
            '--tram-extrinsics', 'auto-fixed', '--tram-calibration', 'old-k4a-camera.npz']
    if script == 'run_ufo_workstation_real':
        args += ['--net-if', 'lo']
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(cli.subprocess, 'Popen', lambda *_a, **_kw: pytest.fail('Unexpected subprocess'))
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert 'cannot be combined' in capsys.readouterr().err


def test_source_runtime_check_accepts_auto_fixed_without_camera_access(monkeypatch, tmp_path, capsys):
    from robojudo.video import backends
    cli = load_script('run_ufo_video_source')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['source', '--variant', 'tram', '--camera', '0',
                                     '--tram-extrinsics', 'auto-fixed', '--check-runtime'])
    received, closed = [], []

    def create(options):
        received.append(options)
        return SimpleNamespace(close=lambda: closed.append(True))

    monkeypatch.setattr(backends, 'create_backend', create)
    cli.main()
    assert received[0].tram_calibration is None
    assert received[0].tram_extrinsics == 'auto-fixed'
    assert closed == [True]
    assert 'Vision runtime ready' in capsys.readouterr().out
