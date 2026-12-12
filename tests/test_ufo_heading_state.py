"""Heading arming and calibration integration with actual models, no robot transport."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_ufo_amo import Clock, FakeEnv, amo, cycle, prepared, run_for
from ufo_controls import RootControls

import robojudo.environment
import robojudo.pipeline.ufo_amo_pipeline as base
import robojudo.pipeline.ufo_heading_pipeline as module
from robojudo.config.config_manager import ConfigManager
from robojudo.estimation.sensor_stream import EstimatorFault
from robojudo.video.c_full4_assets import DEFAULT_POLICY


class Sensors:
    def __init__(self, *args, **kwargs):
        self.epoch = 0
        self.ready = False
        self.stale_epoch = False
        self.failed = False

    def latest(self, require_fresh=False):
        if self.failed:
            raise EstimatorFault("AHRS failure")
        q = np.asarray(ConfigManager("g1_ufo_video_camera_c_full4").get_cfg().policy.action_dof.default_pos)
        return dict(
            epoch=self.epoch - 1 if self.stale_epoch else self.epoch,
            ready=self.ready,
            count=200 if self.ready else 0,
            age_s=0.001,
            received_at=time.monotonic(),
            timestamp=0.0,
            R=np.eye(3),
            quaternion=np.array([1.0, 0, 0, 0]),
            omega=np.zeros(3),
            q=q,
            dq=np.zeros(29),
        )

    def calibrate(self):
        self.epoch += 1
        return self.epoch

    def close(self):
        pass


class Env(FakeEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reader = SimpleNamespace(_condition=threading.Condition(), sensor_callback=None, sensor_stream_fault=None)


@pytest.fixture(params=["c-full4"])
def pipeline(monkeypatch, request):
    if not DEFAULT_POLICY.exists():
        pytest.skip("Install C_full4 package")
    from robojudo.deploy.models import CONTROL_MODELS
    from robojudo.pipeline import pipeline_registry
    model = CONTROL_MODELS[request.param]
    if request.param == "c-full4" and not model.assets().DEFAULT_POLICY.exists():
        pytest.skip("Install C_full4 package")
    cfg = ConfigManager("g1_ufo_video_real_workstation" + model.config_suffix).get_cfg()
    pipeline_class = pipeline_registry.get(cfg.pipeline_type)
    cfg.env.unitree.net_if = "lo"
    cfg.auto_debug_mode = False
    clock = Clock()
    controls = RootControls(clock)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    monkeypatch.setattr(module, "EstimatorProcess", Sensors)
    monkeypatch.setattr(robojudo.environment, "UnitreeG1DdsEnv", Env)
    monkeypatch.setattr(base, "CtrlManager", lambda *a, **k: controls)
    p = pipeline_class(cfg, clock=clock)
    p.test_clock = clock
    p.test_controls = controls
    yield p
    p.safe_stop()
    p.ctrl_manager.shutdown()
    p.env.shutdown()


def calibrating(p):
    amo(p)
    cycle(p, {"B": True})
    run_for(p, 0.52)
    assert p.real_state == "CALIBRATING"


def tracking(p):
    calibrating(p)
    p.estimator.ready = True
    cycle(p)
    run_for(p, 0.52)
    assert p.real_state == "TRACKING"


def test_explicit_held_reference_continues_tracking_then_loss_returns_to_amo(pipeline, monkeypatch):
    p = pipeline
    tracking(p)
    original = p.test_controls.get_ctrl_data
    count = [0]

    def held_controls(data):
        ctrl = original(data)
        count[0] += 1
        ctrl.LatentCtrl.update(held=True, capture_time=p.test_clock() - 1., produced_time=p.test_clock())
        if count[0] == 10:
            ctrl.LatentCtrl.update(held=False, valid=False, person_lost=True)
        return ctrl

    monkeypatch.setattr(p.test_controls, "get_ctrl_data", held_controls)
    for _ in range(9):
        cycle(p)
        assert p.real_state == "TRACKING" and not p._fault_stop
        assert p.video_metrics[-1]["held"]
    cycle(p)
    assert p.real_state == "TO_AMO" and not p._fault_stop


def test_startup_and_a_before_y_no_policy_takeover(pipeline):
    p = pipeline
    p.prepare()
    p.step(dry_run=True)
    cycle(p)
    p.safe_stop()
    assert not p.env.commands and not p.env.holds
    prepared(p)
    cycle(p, {"B": True})
    assert p.real_state == "PREPARED" and not p.counts["UFO_inferences"]


def test_calibration_epoch_and_actual_action_history(pipeline):
    p = pipeline
    calibrating(p)
    assert not p.counts["UFO_inferences"]
    p.estimator.ready = True
    p.estimator.stale_epoch = True
    run_for(p, 0.5)
    assert p.real_state == "CALIBRATING"
    p.estimator.stale_epoch = False
    cycle(p)
    run_for(p, 0.52)
    assert p.real_state == "TRACKING" and p._epoch == 1 and p.estimator.epoch == 1
    np.testing.assert_allclose(
        p.policy.last_action,
        np.clip((p.env.commands[-1][0] - p.policy.default_pos) / p.policy.target_scale, -5, 5),
        atol=1e-6,
    )
    assert p.video_metrics[-1]["policy_sha256"] == p.policy.policy_sha256
    assert len(p.env.commands) == p.counts["commands_sent"]


@pytest.mark.parametrize("condition", ["Y", "X", "session", "lost", "stale", "timeout"])
def test_calibration_cancellation(pipeline, condition):
    p = pipeline
    calibrating(p)
    if condition == "session":
        p.test_controls.session = 99
    elif condition == "lost":
        p.test_controls.lost = True
    elif condition == "stale":
        p.test_controls.lag = 0.201
    elif condition == "timeout":
        p.test_clock.now += 10.1
    cycle(p, {condition: True} if condition in ("Y", "X") else None)
    assert p.real_state == "TO_AMO" and not p._fault_stop
    p.test_controls.lag = 0
    p.test_controls.lost = False
    run_for(p, 0.6)
    p.estimator.ready = True
    run_for(p, 0.3)
    assert p.real_state == "AMO" and not p.counts["UFO_inferences"]


def test_r2_priority_and_new_a_y_b_required(pipeline):
    p = pipeline
    tracking(p)
    before = p.counts["UFO_inferences"]
    cycle(p, {"R2": True, "B": True, "Y": True, "A": True})
    assert p.real_state == "STOPPED" and p.counts["UFO_inferences"] == before
    cycle(p)
    cycle(p, {"B": True})
    cycle(p, {"Y": True})
    assert p.real_state == "STOPPED"
    cycle(p)
    cycle(p, {"A": True})
    run_for(p, 3.02)
    cycle(p, {"Y": True})
    run_for(p, 0.52)
    cycle(p, {"B": True})
    run_for(p, 0.52)
    assert p._epoch == 2


@pytest.mark.parametrize("fault", ["sensor", "stream", "send"])
def test_hard_fault_stays_locked(pipeline, fault):
    p = pipeline
    tracking(p)
    before = p.counts["UFO_inferences"]
    if fault == "sensor":
        p.estimator.failed = True
    if fault == "stream":
        p.env._reader.sensor_stream_fault = "CRC failed"
    if fault == "send":
        p.env.fail = True
    cycle(p)
    assert p.real_state == "STOPPED" and p._fault_stop
    p.estimator.failed = False
    p.env.fail = False
    p.env._reader.sensor_stream_fault = None
    cycle(p)
    cycle(p, {"A": True})
    assert p.real_state == "STOPPED"
    assert p.counts["UFO_inferences"] <= before + 1
