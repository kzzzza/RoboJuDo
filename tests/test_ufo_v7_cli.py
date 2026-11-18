"""V7 launch routing and all-model warmup order, without any processes/devices."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_workstation_cli import load_script


@pytest.mark.parametrize("workstation", [False, True])
def test_v7_warms_visual_before_control(monkeypatch, tmp_path, workstation):
    name = "run_ufo_workstation_real" if workstation else "run_ufo_camera_demo"
    cli = load_script(name)
    args = [name, "--policy-version", "v7", "--no-preview", "--output", str(tmp_path)]
    if workstation:
        args += ["--net-if", "lo"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    commands = []
    checks = []

    def spawn(command, **kwargs):
        commands.append(command)
        assert kwargs["env"]["OPENBLAS_NUM_THREADS"] == "1"
        if len(commands) == 1:
            assert "--emit-root" in command
            Path(command[command.index("--ready-file") + 1]).write_text("{}")
            return SimpleNamespace(pid=100, poll=lambda: 0, returncode=0)
        assert "g1_ufo_video_real_workstation_v7" in command if workstation else "g1_ufo_video_camera_v7" in command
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
    if workstation:
        assert checks[-1][-3:] == ["--net-if", "lo", "--read-only"]
        assert checks[-1][1].endswith("check_ufo_v7.py")


def test_incompatible_v7_variant_rejected_before_process(monkeypatch):
    cli = load_script("run_ufo_workstation_real")
    monkeypatch.setattr(sys, "argv", ["runner", "--policy-version", "v7", "--variant", "tcn", "--net-if", "lo"])
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("Unexpected process"))
    with pytest.raises(SystemExit):
        cli.main()
