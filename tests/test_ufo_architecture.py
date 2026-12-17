"""Public model contracts and extension points after the UFO consolidation."""
import struct
import time
from types import SimpleNamespace

import numpy as np
import pytest

from robojudo.config.config_manager import ConfigManager
from robojudo.deploy.models import CONTROL_MODELS, validate_reference
from robojudo.video.backends import backend_type, vision_registry
from robojudo.video.latent_packet import VARIANT_IDS, decode_packet, encode_packet


@pytest.mark.parametrize("variant,number", [("tcn", 1), ("tcn-gru", 3)])
def test_wire_ids_survive_retirement(variant, number):
    now = time.monotonic()
    packet = encode_packet(variant, 1, now, np.zeros(256, np.float32), produced_time=now)
    assert packet[:4] == b"RZ02" and packet[4] == number
    assert decode_packet(packet).variant == variant
    for retired in (0, 2, 4):
        old = packet[:4] + struct.pack("B", retired) + packet[5:]
        with pytest.raises(ValueError, match="header"):
            decode_packet(old)


def test_retired_public_interfaces_fail_and_heading_uses_native_composition():
    from robojudo.pipeline import Pipeline, pipeline_registry
    from robojudo.pipeline.ufo_amo_pipeline import UfoAmoPipeline
    from robojudo.pipeline.ufo_heading_pipeline import UfoHeadingPipeline
    from robojudo.policy import policy_registry
    assert Pipeline in UfoAmoPipeline.__bases__
    assert UfoHeadingPipeline.__bases__ == (UfoAmoPipeline,)
    for registry, name in ((pipeline_registry, "UfoV7Pipeline"), (policy_registry, "UfoV7Policy"), (pipeline_registry, "UfoV8Pipeline"), (policy_registry, "UfoV8Policy")):
        with pytest.raises(NotImplementedError):
            registry.get(name)
    with pytest.raises(NotImplementedError):
        ConfigManager("g1_ufo_video_camera_v7")
    for retired in ("original", "mlp", "tram"):
        with pytest.raises(ValueError):
            backend_type(retired)


@pytest.mark.parametrize("variant", list(VARIANT_IDS))
def test_reference_capabilities_and_registry(variant):
    cls = backend_type(variant)
    assert vision_registry.get(cls.__name__) is cls
    validate_reference(CONTROL_MODELS["m0"], variant)
    if variant == "tcn":
        with pytest.raises(ValueError, match="root_quaternion"):
            validate_reference(CONTROL_MODELS["c-full4"], variant)
    else:
        validate_reference(CONTROL_MODELS["c-full4"], variant)


@pytest.mark.parametrize("script,arguments", [
    ("run_ufo_camera_demo", ["--variant", "tram"]),
    ("run_ufo_workstation_real", ["--net-if", "lo", "--variant", "tram"]),
    ("run_ufo_video_source", ["--camera", "0", "--variant", "tram"]),
    ("run_ufo_camera_demo", ["--tram-extrinsics", "auto-fixed"]),
    ("run_pipeline", ["--latent-variant", "tram"]),
    ("replay_ufo_latents", ["--latent-dir", "/tmp/unused", "--variant", "tram"]),
    ("run_ufo_video_experiments", ["--variants", "tram"]),
])
def test_removed_tram_options_fail_before_launch(monkeypatch, script, arguments):
    import sys
    from test_workstation_cli import load_script
    cli = load_script(script)
    monkeypatch.setattr(sys, "argv", [script, *arguments])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_cpu_override_new_name_wins_and_legacy_warns(monkeypatch, caplog):
    import logging
    from robojudo.video.cpu_affinity import cpu_override
    # The deployment logger has its own handler. Expose it to pytest for this test only.
    monkeypatch.setattr(logging.getLogger("robojudo"), "propagate", True)
    monkeypatch.setenv("UFO_V7_CONTROL_CPU", "2")
    monkeypatch.delenv("UFO_CONTROL_CPU", raising=False)
    assert cpu_override("control") == "2"
    assert "deprecated" in caplog.text
    monkeypatch.setenv("UFO_CONTROL_CPU", "4")
    assert cpu_override("control") == "4"


def test_backend_adapter_preserves_current_frame_root_and_flushes():
    from robojudo.video.backends.tcn import TcnGruBackend
    from robojudo.video.vision_worker import Sample
    backend = object.__new__(TcnGruBackend)
    sample = Sample(3, 7, .1, 20., None)
    resets = []
    backend.worker = SimpleNamespace(
        last_root_reference=(3, np.ones(3), np.array([1., 0, 0, 0])),
        process=lambda frames, **kw: [[(sample, np.zeros(256), kw["finalize"])]],
        reset_stream=lambda: resets.append(True))
    value, = backend.process([])
    assert value.frame_id == 3 and value.source_frame_id == 7
    np.testing.assert_array_equal(value.root_position, [1, 1, 1])
    assert not value.eof
    final, = backend.finish()
    assert final.eof
    backend.reset()
    assert resets == [True]


def test_non_ufo_config_does_not_acquire_latent_requirements():
    from robojudo.deploy.models import configure_policy_options
    cfg = ConfigManager("g1").get_cfg()
    args = SimpleNamespace(latent_variant=None, policy_path=None)
    configure_policy_options(cfg, args)
    assert args.latent_variant is None
    assert all(c.ctrl_type != "LatentCtrl" for c in cfg.ctrl)


@pytest.mark.parametrize('script', ['run_ufo_camera_demo.py', 'run_ufo_workstation_real.py', 'run_ufo_video_source.py'])
def test_thin_entrypoint_works_without_pythonpath(tmp_path, script):
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, str(root / 'scripts' / script), '--help'],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'tcn-gru' in result.stdout and 'tram' not in result.stdout
