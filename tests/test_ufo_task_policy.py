"""CPU-only asset check. Run this file as a script with three model paths."""
import argparse
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch


def _headless():
    # Avoid importing unrelated optional hardware, gamepad, and GUI modules.
    root = Path(__file__).resolve().parents[1]
    for name in ("robojudo", "robojudo.environment", "robojudo.config", "robojudo.config.g1",
                 "robojudo.config.g1.env", "robojudo.config.g1.policy"):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = package
    from robojudo.config.config_class import Config
    from robojudo.config.global_path import ASSETS_DIR, ROOT_DIR, THIRD_PARTY_DIR
    config = sys.modules["robojudo.config"]
    config.Config, config.ASSETS_DIR = Config, ASSETS_DIR
    config.ROOT_DIR, config.THIRD_PARTY_DIR = ROOT_DIR, THIRD_PARTY_DIR


class _Unused:
    def __fspath__(self):
        raise AssertionError("an unselected directory was accessed")


def _reject(function):
    try:
        function()
    except ValueError:
        return
    raise AssertionError("expected task contract rejection")


def check(stable, stable_b, assets):
    from robojudo.config.g1.policy.g1_ufo_c_full4_policy_cfg import G1UfoCFull4PolicyCfg
    from robojudo.policy.ufo_c_full4_policy import UfoCFull4Policy
    from robojudo.policy.ufo_task_policy import make_task_policy, _verified, NEW_B, NEW_C
    from robojudo.video.c_full4_assets import BACKWARD_SHA

    other = _Unused()
    ref = UfoCFull4Policy(G1UfoCFull4PolicyCfg(model_dir=str(stable), policy_path=str(stable / "best.pt")))
    _reject(lambda: make_task_policy("wrong", other, other, other, True))
    _reject(lambda: make_task_policy("192m", other, other, other, "False"))
    _reject(lambda: make_task_policy("stable", stable, assets / "model/backward_encoder.onnx", other, True))
    _reject(lambda: _verified(assets / "model/backward_encoder.onnx", BACKWARD_SHA))
    _reject(lambda: _verified(stable_b, NEW_B))
    _reject(lambda: _verified(stable / "best.pt", NEW_C))
    for model in ("stable", "192m"):
        for yaw in (True, False):
            dirs = (stable, stable_b, other) if model == "stable" else (other, other, assets)
            policy, backward = make_task_policy(model, *dirs, yaw)
            assert policy.model_name == model and policy.yaw_enabled is yaw
            assert policy.selected_step == ((16000 if model == "stable" else 14000) if yaw else 0)
            for session in (policy.actor, backward):
                opt = session.get_session_options()
                assert opt.intra_op_num_threads == opt.inter_op_num_threads == 1
            np.testing.assert_allclose(policy.target_scale, ref.target_scale, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(policy.default_pos, ref.default_pos)
            disabled = not yaw
            if disabled:
                assert policy.correction is None
            rng = np.random.default_rng(4728)
            baseline = model == "stable" and yaw
            stream = [policy, ref] if baseline else [policy]
            for item in stream:
                item.reset()
            for i in range(12):
                phase = i * 0.3
                feed = {k: rng.normal(0., 0.2, (1, n)).astype(np.float32)
                        for k, n in (("state", 64), ("privileged_state", 463))}
                z = backward.run(["z"], feed)[0][0]
                assert abs(np.linalg.norm(z)-16.) < .001
                source = dict(session_id=1, frame_id=i, sample_time=.02*i, root_quaternion=np.array(
                    [np.cos(phase/2), 0., 0., np.sin(phase/2)]), z=z)
                sensor = dict(ready=True, R=np.eye(3), q=policy.default_pos+rng.normal(0., .1, 29),
                              dq=rng.normal(0., .2, 29), omega=np.array([.03, .01, -.4]))
                results = []
                for item in stream:
                    if i == 0:
                        item.anchor(sensor, source)
                    item.update_sensor(sensor)
                    obs, _ = item.get_observation(None, {"LatentCtrl": source})
                    action = item.get_action(obs)
                    item.record_applied(item.default_pos + .95*action)
                    results.append((obs, action, item.last_corrected_z, item.last_raw_action, item.last_action))
                assert all(np.isfinite(x).all() for x in results[0])
                assert policy.correction_fallback_count == 0
                if disabled:
                    np.testing.assert_array_equal(z, policy.last_corrected_z)
                    raw = policy.actor.run(["action"], {"actor_obs": obs[None]})[0][0]
                    np.testing.assert_array_equal(action, 5*np.clip(raw, -1, 1)*policy.target_scale)
                elif baseline:
                    for x, y in zip(*results):
                        np.testing.assert_array_equal(x, y)
                else:
                    # Independent reconstruction of the pre-Actor heading correction.
                    goal = torch.tensor([[np.sin(phase), np.cos(phase)]*2], dtype=torch.float32)
                    u = torch.from_numpy(z[None]) + policy.correction.net(torch.cat((torch.from_numpy(obs[None]), goal), -1))
                    expected = u / (u.norm()/torch.from_numpy(z).norm())
                    np.testing.assert_allclose(policy.last_corrected_z, expected[0].numpy(), rtol=0, atol=1e-5)
            _reject(lambda: policy.get_action(np.full(721, np.nan)))
            print(json.dumps(dict(model=model, yaw=yaw, steps=i+1, sha=policy.policy_sha256,
                                  threads=policy.actor_threads, passed=True)), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This test requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stable_dir", "stable_b", "new_assets"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _headless()
    check(args.stable_dir, args.stable_b, args.new_assets)
