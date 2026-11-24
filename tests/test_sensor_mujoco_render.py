"""Async MuJoCo sensors keep advancing when display/encoding blocks, without GL."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from robojudo.config.g1.g1_ufo_video_cfg import G1SensorMujocoEnvCfg
from robojudo.environment.sensor_mujoco_env import SensorMujocoEnv


@pytest.fixture
def environment():
    # This loads only the simulation XML: no policy, SDK, display or camera.
    env = SensorMujocoEnv(G1SensorMujocoEnvCfg(render=False, visualize_extras=False))
    env.support_pose = env.data.qpos[:7].copy()
    yield env
    env.shutdown()


class BlockedConsumer:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.is_alive = True
        self.cam = SimpleNamespace(lookat=np.zeros(3))
        self.data = None

    def render(self):
        self._block()

    def write_frame(self, data):
        self.data = data
        self._block()

    def _block(self):
        self.frozen = (self.data.time, self.data.qpos.copy(), self.data.qvel.copy(), self.data.sensordata.copy())
        self.entered.set()
        if not self.release.wait(2):
            raise TimeoutError("Test did not release the simulated display/encoder")

    def close(self):
        self.is_alive = False
        self.release.set()


@pytest.mark.parametrize("consumer_type", ["viewer", "video_recorder"])
def test_blocked_output_preserves_native_sensors_and_snapshot(environment, consumer_type):
    env = environment
    consumer = BlockedConsumer()
    setattr(env, consumer_type, consumer)
    samples = []
    condition = threading.Condition()
    errors = []

    def record(data):
        with condition:
            samples.append(float(data.time))
            condition.notify_all()

    def send():
        try:
            env.step(env.dof_pos)
        except BaseException as exc:
            errors.append(exc)

    env.sensor_callback = record
    caller = threading.Thread(target=send, daemon=True)
    caller.start()
    try:
        assert consumer.entered.wait(1), "The display/encoder was not reached"
        assert consumer.data is not env.data
        with condition:
            initial_count = len(samples)
            assert condition.wait_for(lambda: len(samples) >= initial_count + 6, timeout=0.5), (
                "A blocked output stopped the independent 200Hz sensor stream"
            )
            times = np.asarray(samples)
        with env._physics_lock:
            assert env.data.time > consumer.frozen[0] + 0.02
        assert consumer.data.time == consumer.frozen[0]
        np.testing.assert_array_equal(consumer.data.qpos, consumer.frozen[1])
        np.testing.assert_array_equal(consumer.data.qvel, consumer.frozen[2])
        np.testing.assert_array_equal(consumer.data.sensordata, consumer.frozen[3])
        # No skipped or duplicate native samples can be hidden by render catchup.
        np.testing.assert_allclose(np.diff(times), 0.005, atol=1e-10, rtol=0)
        assert not env._physics_error
        assert caller.is_alive(), "Output must still be blocked while sensors advance"
    finally:
        consumer.release.set()
        caller.join(timeout=2)
    assert not caller.is_alive()
    assert not errors


def test_direct_render_updates_snapshot_without_advancing_or_mutating_physics(environment):
    env = environment
    before_time = float(env.data.time)
    before_q = env.data.qpos.copy()
    before_dq = env.data.qvel.copy()
    before_ctrl = env.data.ctrl.copy()
    rendered = []

    class Viewer:
        is_alive = True
        cam = SimpleNamespace(lookat=np.zeros(3))

        def render(self):
            rendered.append((self.data.time, self.data.qpos.copy()))
            # Vendor mouse perturbations modify its data; these changes must
            # never overwrite live state or be reused as the next snapshot.
            self.data.qpos[:] += 123
            self.data.qvel[:] = 321
            self.data.ctrl[:] = 999

        def close(self):
            self.is_alive = False

    env.viewer = Viewer()
    # DISARMED invokes render_frame directly, before any physics thread exists.
    env.render_frame()
    env.render_frame()
    assert env._physics_thread is None
    assert env.data.time == before_time
    np.testing.assert_array_equal(env.data.qpos, before_q)
    np.testing.assert_array_equal(env.data.qvel, before_dq)
    np.testing.assert_array_equal(env.data.ctrl, before_ctrl)
    assert env.viewer.data is not env.data
    assert len(rendered) == 2
    for timestamp, q in rendered:
        assert timestamp == before_time
        np.testing.assert_array_equal(q, before_q)
    np.testing.assert_array_equal(env.viewer.cam.lookat, before_q[:3])
