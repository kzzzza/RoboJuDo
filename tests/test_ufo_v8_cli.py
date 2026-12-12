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
    commands = []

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
        monkeypatch.setattr(cli.subprocess, "run", lambda *_a, **_k: pytest.fail("Unexpected preflight subprocess"))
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
        assert commands[1][commands[1].index("--sensor-clock") + 1] == "dds-source"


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


@pytest.mark.parametrize("version", ["v8", "c-full4"])
@pytest.mark.parametrize("clock", [None, "tick", "dds-source"])
def test_runner_configures_sensor_clock_without_readiness_file(version, clock):
    from robojudo.config.config_manager import ConfigManager
    from robojudo.deploy.models import CONTROL_MODELS, configure_policy_options

    cfg = ConfigManager("g1_ufo_video_real_workstation" + CONTROL_MODELS[version].config_suffix).get_cfg()
    cfg.env.sensor_clock = "dds-source"
    args = SimpleNamespace(latent_variant=None, policy_path=None, sensor_clock=clock)
    configure_policy_options(cfg, args)
    assert cfg.env.sensor_clock == (clock or "dds-source")
    assert "real_readiness_file" not in type(cfg).model_fields
    # Removing startup admission must not change runtime limits or A/Y/B timing.
    assert cfg.estimate_timeout_s == .15
    assert (cfg.init_seconds, cfg.settle_seconds, cfg.switch_seconds) == (3., .5, .5)


@pytest.mark.parametrize("config", ["g1_ufo_video_real_workstation_amo", "g1_ufo_video_camera_v8"])
def test_runner_rejects_sensor_clock_for_environments_without_raw_device_clock(config):
    from robojudo.config.config_manager import ConfigManager
    from robojudo.deploy.models import configure_policy_options

    cfg = ConfigManager(config).get_cfg()
    with pytest.raises(ValueError, match="heading-policy real environment"):
        configure_policy_options(cfg, SimpleNamespace(latent_variant=None, policy_path=None, sensor_clock="dds-source"))
