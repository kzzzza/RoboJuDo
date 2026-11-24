"""V8 policy contracts against the supplied, unmodified heading controller math."""

import sys
import types

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from robojudo.config.g1.policy.g1_ufo_m0_policy_cfg import G1UfoM0PolicyCfg
from robojudo.environment.utils.real_target_guard import RealTargetGuard
from robojudo.policy.ufo_v8_policy import HISTORY, UfoV8Policy, YawAlignment, heading
from robojudo.video.v8_assets import MODEL_NAMES, V8_DIR, resolve_policy, verify_v8
from robojudo.estimation.v8_math import matrix

torch.set_num_threads(1)
ASSETS = pytest.mark.skipif(not (V8_DIR / "models/C64.pt").exists(), reason="Install the verified V8 model package")
STEPS = dict(abc=18000, A24=12000, A36=12000, A48=20000, A60=18000, Afull=20000, C32=20000, C64=18000)


def config(path=None):
    # The approved M0 joint/PD profile is shared by the residual policy. This
    # isolates numerical contract tests from the CLI/config routing tests.
    return G1UfoM0PolicyCfg().model_copy(
        update={"policy_type": "UfoV8Policy", "model_dir": str(V8_DIR), "policy_path": path}
    )


def reference(frame=0, yaw=0.0, *, session=9, z=None):
    if z is None:
        z = np.zeros(256, dtype=np.float32)
        z[0] = 16
    return dict(
        session_id=session,
        frame_id=frame,
        sample_time=frame / 30.0,
        root_position=np.zeros(3),
        root_quaternion=Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]],
        z=z,
    )


def sensor(policy, euler=(0.2, -0.15, 0.4), phase=0.0):
    qhat = torch.from_numpy(Rotation.from_euler("xyz", euler).as_quat()[[3, 0, 1, 2]].astype(np.float32))[None]
    joints = policy.default_pos.astype(np.float32) + (0.01 * np.sin(phase + np.arange(29))).astype(np.float32)
    velocity = (0.1 * np.cos(phase + np.arange(29))).astype(np.float32)
    omega = np.array([0.12, -0.08, 0.15], dtype=np.float32)
    return dict(ready=True, q=joints, dq=velocity, omega=omega, R=matrix(qhat)[0].numpy()), qhat


@pytest.fixture(scope="module")
def supplied_control():
    if not (V8_DIR / "control.py").exists():
        pytest.skip("Install the V8 runtime sources")
    verify_v8()
    # Only these reviewed math/class definitions execute. Restore the absolute
    # vendor import immediately so no model/control namespace leaks to the app.
    model = types.ModuleType("_test_v8_supplied_model")
    control = types.ModuleType("_test_v8_supplied_control")
    exec(compile((V8_DIR / "model.py").read_bytes(), "v8-supplied/model.py", "exec"), model.__dict__)
    previous = sys.modules.get("model")
    try:
        sys.modules["model"] = model
        exec(compile((V8_DIR / "control.py").read_bytes(), "v8-supplied/control.py", "exec"), control.__dict__)
    finally:
        if previous is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = previous
    return control


@ASSETS
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_eight_checkpoints_load_and_infer_on_cpu(name):
    policy = UfoV8Policy(config(name))
    measured, _ = sensor(policy)
    source = reference(yaw=1.5)
    policy.update_sensor(measured)
    policy.anchor(measured, source)
    observation, extras = policy.get_observation(None, {"LatentCtrl": source})
    before = policy.last_action.copy()
    offsets = policy.get_action(observation)
    assert observation.shape == (721,) and offsets.shape == (29,)
    assert np.isfinite(offsets).all() and np.isfinite(policy.default_pos + offsets).all()
    assert policy.selected_step == STEPS[name]
    assert policy.policy_path.name == name + ".pt"
    assert extras["command_yaw_rad"] == 0
    assert abs(policy.last_residual).max() <= 0.050001
    assert abs(policy.last_combined).max() <= 1
    assert {parameter.device.type for parameter in policy.residual.parameters()} == {"cpu"}
    np.testing.assert_array_equal(policy.last_action, before)


@ASSETS
def test_default_model_is_c64_without_claiming_it_is_best():
    policy = UfoV8Policy(config())
    assert policy.policy_path == (V8_DIR / "models/C64.pt").resolve()
    assert policy.selected_step == 18000


@ASSETS
@pytest.mark.parametrize("field", ["kp", "kd", "effort_limits"])
def test_policy_rejects_pd_or_action_scale_profile_changes(field):
    cfg = config().model_copy(deep=True)
    if field == "effort_limits":
        cfg.effort_limits[0] += 1
    else:
        values = cfg.action_dof.stiffness if field == "kp" else cfg.action_dof.damping
        values[0] += 1
    with pytest.raises(ValueError, match="deployment contract"):
        UfoV8Policy(cfg)


@ASSETS
def test_465_history_721_actor_725_residual_and_actual_targets_match_supplied_math(supplied_control):
    policy = UfoV8Policy(config("C64"))
    checkpoint = torch.load(policy.policy_path, map_location="cpu", weights_only=True)
    residual = supplied_control.Residual(checkpoint["config"]["residual_bound"]).eval().requires_grad_(False)
    residual.load_state_dict(checkpoint["residual"], strict=True)
    assert tuple(supplied_control.HISTORY) == HISTORY
    history = {key: torch.zeros(1, 4, size) for key, size in supplied_control.HISTORY}
    default = torch.from_numpy(policy.default_pos.astype(np.float32))[None]
    actual = np.linspace(-1.0, 1.0, 29).astype(np.float32)
    policy.record_applied(policy.default_pos + actual * policy.target_scale)
    last = torch.from_numpy(policy.last_action.copy())[None]
    policy.anchor(None, reference(yaw=2.8))
    np.testing.assert_allclose(policy.last_action, actual, atol=1e-7)
    guard = RealTargetGuard(policy.cfg_action_dof.position_limits, np.full(29, 0.2), 0.02, 0.5)
    generator = np.random.default_rng(213)
    latents = generator.normal(size=(16, 256)).astype(np.float32)
    latents *= 16 / np.linalg.norm(latents, axis=1, keepdims=True)

    def actor(obs):
        return torch.from_numpy(policy.actor.run(None, {"actor_obs": obs.numpy()})[0])

    for index in range(30):
        frame = index // 2  # Repeated atomic packets must preserve their yaw.
        goal = frame * 0.04
        z = latents[frame]
        source = reference(frame, 2.8 + goal, z=z)
        measured, qhat = sensor(policy, euler=(0.2, -0.15, 0.4 + index * 0.005), phase=index * 0.03)
        policy.update_sensor(measured)
        observation, extras = policy.get_observation(None, {"LatentCtrl": source})
        tq = torch.from_numpy(measured["q"])[None]
        tdq = torch.from_numpy(measured["dq"])[None]
        gyro = torch.from_numpy(measured["omega"])[None]
        with torch.inference_mode():
            local, expected_history = supplied_control.policy_observation(tq, tdq, gyro, qhat, last, history, default)
            expected = torch.cat((local, torch.from_numpy(z)[None]), -1)
            action, delta, next_history = supplied_control.action(
                actor,
                residual,
                tq,
                tdq,
                gyro,
                qhat,
                last,
                history,
                default,
                torch.from_numpy(z)[None],
                torch.tensor([goal], dtype=torch.float32),
            )
        np.testing.assert_allclose(observation, expected[0].numpy(), atol=3e-7, rtol=1e-6)
        assert extras["command_yaw_rad"] == pytest.approx(goal, abs=1e-7)
        offsets = policy.get_action(observation)
        np.testing.assert_allclose(policy.last_residual, delta[0].numpy(), atol=2e-7, rtol=1e-5)
        np.testing.assert_allclose(policy.last_combined, action[0].numpy(), atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(offsets, 5 * action[0].numpy() * policy.target_scale, atol=2e-6, rtol=1e-5)
        for key, _ in HISTORY:
            np.testing.assert_allclose(np.asarray(policy.history[key]), expected_history[key][0].numpy(), atol=3e-7)
        previous = policy.last_action.copy()
        if index % 5 != 3:
            # Model a switch blend followed by the same final position/slew guard
            # used for real targets; only that successful output is recorded.
            blended = measured["q"] * 0.7 + (policy.default_pos + offsets) * 0.3
            sent = guard.filter(blended, measured["q"])
            actual = np.clip((sent - policy.default_pos) / policy.target_scale, -5, 5).astype(np.float32)
            policy.record_applied(sent)
            np.testing.assert_allclose(policy.last_action, actual, atol=1e-7)
        else:
            # A failed send must not become action history.
            np.testing.assert_array_equal(policy.last_action, previous)
        last = torch.from_numpy(policy.last_action.copy())[None]
        history = next_history


def test_yaw_alignment_anchors_video_heading_and_only_advances_new_packets():
    alignment = YawAlignment(reference(yaw=np.deg2rad(179)))
    assert alignment.update(reference(yaw=np.deg2rad(179))) == 0
    next_packet = reference(1, np.deg2rad(-179))
    assert alignment.update(next_packet) == pytest.approx(np.deg2rad(2), abs=1e-9)
    assert alignment.update(next_packet) == pytest.approx(np.deg2rad(2), abs=1e-9)
    with pytest.raises(ValueError, match="session"):
        alignment.update(reference(2, 0.0, session=10))
    with pytest.raises(ValueError, match="Out-of-order"):
        alignment.update(reference(0, 0.0))
    with pytest.raises(ValueError, match="Out-of-order"):
        alignment.update({**reference(2, 0.0), "sample_time": next_packet["sample_time"]})


def test_yaw_alignment_preserves_multiple_turns_across_pi():
    initial = np.deg2rad(179)
    alignment = YawAlignment(reference(yaw=initial))
    for frame in range(1, 300):
        relative = frame * np.deg2rad(5)
        assert alignment.update(reference(frame, initial + relative)) == pytest.approx(relative, abs=2e-12)


@pytest.mark.parametrize("value", [[0, 0, 0, 0], [np.nan, 0, 0, 1], [1, 0, 0], [2, 0, 0, 0]])
def test_invalid_wxyz_reference_rejected(value):
    with pytest.raises(ValueError):
        heading(value)


@ASSETS
def test_residual_sum_clips_once_then_maps_offsets_and_records_actual_target():
    policy = UfoV8Policy(config())
    policy.actor = types.SimpleNamespace(run=lambda *args: [np.full((1, 29), 2.0, np.float32)])
    observation = np.zeros(721, dtype=np.float32)
    observation[465] = 16
    previous = policy.last_action.copy()
    offsets = policy.get_action(observation)
    np.testing.assert_allclose(offsets, 5 * policy.target_scale, atol=1e-6)
    np.testing.assert_array_equal(policy.last_action, previous)
    np.testing.assert_array_equal(policy.last_combined, np.ones(29))
    policy.record_applied(policy.default_pos + offsets * 0.3)
    np.testing.assert_allclose(policy.last_action, 1.5, atol=1e-6)
    policy.actor = types.SimpleNamespace(run=lambda *args: [np.full((1, 29), -2.0, np.float32)])
    offsets = policy.get_action(observation)
    np.testing.assert_allclose(offsets, -5 * policy.target_scale, atol=1e-6)
    np.testing.assert_allclose(policy.last_action, 1.5, atol=1e-6)


@ASSETS
def test_anchor_clears_observation_history_but_keeps_actual_amo_target():
    policy = UfoV8Policy(config())
    applied = policy.default_pos + policy.target_scale * np.linspace(-2, 2, 29)
    policy.record_applied(applied)
    for key, size in HISTORY:
        policy.history[key].clear()
        policy.history[key].extend(np.ones(size, np.float32) for _ in range(4))
    before = policy.last_action.copy()
    policy.anchor(None, reference(yaw=1.2))
    np.testing.assert_array_equal(policy.last_action, before)
    for key, size in HISTORY:
        np.testing.assert_array_equal(np.asarray(policy.history[key]), np.zeros((4, size)))
    policy.reset()
    assert policy.alignment is None and policy.sensor is None
    np.testing.assert_array_equal(policy.last_action, np.zeros(29))


@ASSETS
def test_external_policy_path_accepts_same_format(tmp_path):
    checkpoint = torch.load(V8_DIR / "models/A24.pt", map_location="cpu", weights_only=True)
    path = tmp_path / "custom_heading.pt"
    torch.save(checkpoint, path)
    policy = UfoV8Policy(config(str(path)))
    assert policy.policy_path == path.resolve() and policy.selected_step == 12000
    assert resolve_policy("C32").name == "C32.pt"
    assert resolve_policy("C64.pt").name == "C64.pt"
    assert resolve_policy(path) == path.resolve()


@ASSETS
@pytest.mark.parametrize("bad", ["actor", "backward", "shape", "nonfinite", "bound"])
def test_external_checkpoint_rejects_incompatible_contract(tmp_path, bad):
    checkpoint = torch.load(V8_DIR / "models/C64.pt", map_location="cpu", weights_only=True)
    if bad in ("actor", "backward"):
        checkpoint["config"]["frozen_hashes"][bad] = "0" * 64
    elif bad == "shape":
        checkpoint["residual"]["net.0.weight"] = torch.zeros(256, 724)
    elif bad == "nonfinite":
        checkpoint["residual"]["net.0.weight"][0, 0] = torch.nan
    else:
        checkpoint["config"]["residual_bound"] = float("nan")
    path = tmp_path / f"bad-{bad}.pt"
    torch.save(checkpoint, path)
    with pytest.raises((ValueError, RuntimeError)):
        UfoV8Policy(config(str(path)))
