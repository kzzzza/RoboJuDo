"""Heading references, yaw continuity and applied-action history."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from robojudo.policy.ufo_heading_policy import HISTORY, YawAlignment, heading
from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy
from robojudo.config.g1.policy.g1_ufo_c_full4_policy_cfg import G1UfoCFull4PolicyCfg as config
from robojudo.estimation.ahrs_math import matrix
from robojudo.video.c_full4_assets import DEFAULT_POLICY
ASSETS = pytest.mark.skipif(not DEFAULT_POLICY.exists(), reason="Install C_full4 assets")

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
def test_anchor_clears_observation_history_but_keeps_actual_amo_target():
    policy = UfoCFull4Policy(config())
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
