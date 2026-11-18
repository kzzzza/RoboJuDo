"""Deterministic V7 arming/calibration tests; no SDK participant is constructed."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_ufo_amo import Clock, Controls, FakeEnv, amo, cycle, run_for

import robojudo.environment
import robojudo.pipeline.ufo_amo_pipeline as amo_module
import robojudo.pipeline.ufo_v7_pipeline as module
from robojudo.config.config_manager import ConfigManager
from robojudo.video.model_assets import V7_DIR
from robojudo.video.v7_estimator import EstimatorFault


class Sensors:
    def __init__(self, *args, **kwargs):
        self.epoch = 0
        self.ready = False
        self.old_epoch = False
        self.failed = False

    def calibrate(self):
        self.epoch += 1
        return self.epoch

    def latest(self, require_fresh=False):
        if self.failed:
            raise EstimatorFault("test sensor failure")
        cfg = ConfigManager("g1_ufo_video_camera_v7").get_cfg()
        return dict(
            epoch=max(0, self.epoch - 1) if self.old_epoch else self.epoch,
            ready=self.ready,
            age_s=0.001,
            timestamp=0.0,
            received_at=time.monotonic(),
            q=np.asarray(cfg.policy.action_dof.default_pos),
            dq=np.zeros(29),
            omega=np.zeros(3),
            R=np.eye(3),
            p=np.array([0.0, 0.0, 0.8]),
            v=np.zeros(3),
            rho=0.0,
        )

    def close(self):
        pass


class Env(FakeEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reader = SimpleNamespace(_condition=threading.Condition(), sensor_callback=None)


class RootControls(Controls):
    lag = 0.0
    session = 1

    def get_ctrl_data(self, data):
        result = super().get_ctrl_data(data)
        result.LatentCtrl.update(
            root_position=np.array([0.0, 0.0, 0.0]),
            root_quaternion=np.array([1.0, 0.0, 0.0, 0.0]),
            sample_time=self.frame / 30,
            session_id=self.session,
            capture_time=self.clock() - self.lag,
        )
        return result


@pytest.fixture
def pipeline(monkeypatch):
    if not (V7_DIR / "actor.pt").exists():
        pytest.skip("Install V7 assets")
    cfg = ConfigManager("g1_ufo_video_real_workstation_v7").get_cfg()
    cfg.env.unitree.net_if = "lo"
    cfg.auto_debug_mode = False
    clock = Clock()
    controls = RootControls(clock)
    monkeypatch.setenv("UFO_REAL_ROBOT_OK", "1")
    monkeypatch.setattr(module, "check_real_gate", lambda _: None)
    monkeypatch.setattr(module, "EstimatorProcess", Sensors)
    monkeypatch.setattr(robojudo.environment, "UnitreeG1DdsEnv", Env)
    monkeypatch.setattr(amo_module, "CtrlManager", lambda *a, **kw: controls)
    p = module.UfoV7Pipeline(cfg, clock=clock)
    p.test_clock, p.test_controls = clock, controls
    yield p
    p.safe_stop()
    p.env.shutdown()


def calibrating(p):
    amo(p)
    cycle(p, {"B": True})
    run_for(p, 0.52)
    assert p.real_state == "CALIBRATING" and not p.counts["UFO_inferences"]


def tracking(p):
    calibrating(p)
    p.estimator.ready = True
    cycle(p)
    run_for(p, 0.52)
    assert p.real_state == "TRACKING"


def test_startup_and_early_buttons_never_queue(pipeline):
    p = pipeline
    p.prepare()
    p.step(dry_run=True)
    cycle(p, {"B": True, "Y": True})
    run_for(p, 0.1)
    assert not p.env.commands and not p.env.holds
    cycle(p, {"A": True})
    run_for(p, 2.9)
    cycle(p, {"Y": True})
    run_for(p, 0.2)
    assert p.real_state == "PREPARED"


def test_epoch_isolation_and_no_reset_at_handoff(pipeline):
    p = pipeline
    calibrating(p)
    p.estimator.ready = True
    p.estimator.old_epoch = True
    run_for(p, 0.5)
    assert p.real_state == "CALIBRATING" and not p.counts["UFO_inferences"]
    p.estimator.old_epoch = False
    cycle(p)
    assert p.real_state == "TO_UFO" and p._epoch == 1
    run_for(p, 0.52)
    assert p.real_state == "TRACKING" and p.estimator.epoch == 1
    assert len(p.env.commands) == p.counts["commands_sent"]
    np.testing.assert_allclose(
        p.policy.last_action, (p.env.commands[-1][0] - p.policy.default_pos) / p.policy.target_scale, atol=1e-6
    )


@pytest.mark.parametrize("interrupt", ["Y", "X", "stale", "lost", "timeout"])
def test_calibration_interruptions_require_new_b(pipeline, interrupt):
    p = pipeline
    calibrating(p)
    if interrupt in ("Y", "X"):
        cycle(p, {interrupt: True})
    elif interrupt == "stale":
        p.test_controls.lag = 0.201
        cycle(p)
    elif interrupt == "lost":
        p.test_controls.lost = True
        cycle(p)
    else:
        p.test_clock.now += 10.1
        cycle(p)
    assert p.real_state == "TO_AMO" and not p._fault_stop
    p.test_controls.lag = 0
    p.test_controls.lost = False
    run_for(p, 0.6)
    p.estimator.ready = True
    run_for(p, 0.5)
    assert p.real_state == "AMO" and not p.counts["UFO_inferences"]


def test_r2_priority_restart_and_hardware_fault_lock(pipeline):
    p = pipeline
    tracking(p)
    before = p.counts["UFO_inferences"]
    cycle(p, {"R2": True, "Y": True, "B": True, "A": True})
    assert p.real_state == "STOPPED" and p.counts["UFO_inferences"] == before
    cycle(p)
    cycle(p, {"B": True})
    cycle(p, {"Y": True})
    assert p.real_state == "STOPPED"
    cycle(p)
    cycle(p, {"A": True})
    run_for(p, 3.1)
    assert p.real_state == "PREPARED"
    cycle(p, {"Y": True})
    run_for(p, 0.6)
    cycle(p, {"B": True})
    run_for(p, 0.6)
    assert p._epoch == 2
    p.estimator.failed = True
    cycle(p)
    assert p.real_state == "STOPPED" and p._fault_stop
    p.estimator.failed = False
    cycle(p)
    cycle(p, {"A": True})
    assert p.real_state == "STOPPED"


@pytest.mark.parametrize("reason", ["stale", "session", "lost", "Y"])
def test_live_fallback_and_degraded_rho(pipeline, reason):
    p = pipeline
    tracking(p)
    assert p._estimate["rho"] == 0 and not p._fault_stop
    if reason == "stale":
        p.test_controls.lag = 0.201
    if reason == "session":
        p.test_controls.session = 2
    if reason == "lost":
        p.test_controls.lost = True
    cycle(p, {"Y": True} if reason == "Y" else None)
    assert p.real_state == "TO_AMO" and not p._fault_stop


def test_send_failure_latches_without_recording_unsent_action(pipeline):
    p = pipeline
    tracking(p)
    last = p.policy.last_action.copy()
    p.env.fail = True
    cycle(p)
    assert p._fault_stop and p.real_state == "STOPPED"
    np.testing.assert_allclose(p.policy.last_action, last, atol=1e-6)


def test_sensor_stream_fault_holds_fresh_feedback_and_remains_locked(pipeline):
    p = pipeline
    tracking(p)
    before = p.counts["UFO_inferences"]
    p.env._reader.sensor_stream_fault = "CRC error"
    cycle(p)
    assert p._fault_stop and p.real_state == "STOPPED" and p.env.holds
    assert p.counts["UFO_inferences"] == before
    p.env._reader.sensor_stream_fault = None
    cycle(p)
    cycle(p, {"A": True})
    assert p.real_state == "STOPPED"
