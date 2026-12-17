"""CPU test with the paired assets. Run: python tests/test_ufo_video_edit.py --asset-root PATH"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def check(assets):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
    from run_ufo_tasks import Simulator, mj, parse, torch
    from robojudo.tasks.video_edit import VideoEditor
    from robojudo.tasks.walk import VelocityEncoder

    torch.set_num_threads(1)
    args = parse(["walk", "--target", "0", "0"] + (["--asset-root", str(assets)] if assets else []))
    sim = Simulator(args)
    q = sim.home(args)
    joints = q[7:].copy()
    names = sim.env.dof.joint_names
    ed = VideoEditor(joints, names, backward_path=args.stable_b)
    with np.testing.assert_raises(ValueError):
        VideoEditor(joints, list(reversed(names)), backward_path=args.stable_b)
    ref = VelocityEncoder(sim.encoder, q)
    z, off = ed.walk([0., 0.], yaw=3.1)
    np.testing.assert_allclose(z, ref.idle, atol=1e-6)
    assert off == 0.
    for speed, b_cmd in (([.55, 0.], [.78, 0.]), ([-.55, 0.], [-.78, 0.]),
                         ([0., .35], [0., .60]), ([0., -.35], [0., -.78])):
        ed.reset()
        for _ in range(12):
            z, off = ed.walk(speed)
        np.testing.assert_allclose(z, ref(b_cmd), atol=1e-6)
    ed.reset()
    for _ in range(60):
        z, off = ed.walk([0., 0.], .5, 3.1)
    assert .41 < off <= .420001
    z, off = ed.walk([0., 0.], .5, -3.12)
    assert .42 < off < .44
    ed.reset()
    o = sim.encoder.features(q)
    src = dict(qpos=q, z=ref.idle, state=o["state"][0], privileged_state=o["privileged_state"][0])
    saved = {k: v.copy() for k, v in src.items()}
    for v in src.values():
        v.flags.writeable = False
    np.testing.assert_array_equal(ed.video(dict(z=ref.idle), joints), ref.idle)
    with np.testing.assert_raises(ValueError):
        ed.video(dict(z=ref.idle), joints, [.1, 0.])
    with np.testing.assert_raises(ValueError):
        ed.video(src, joints, palms=[[0., np.nan, 0.]]*2)
    with np.testing.assert_raises(ValueError):
        ed.video(src, joints, velocity=[0., np.inf])
    ed.reset()
    for _ in range(10):
        z = ed.video(src, joints, [.2, 0.])
    np.testing.assert_allclose(ed.cmd, [.2, 0.])
    assert not np.array_equal(z, ref.idle) and np.min(ed.support) > .8
    for _ in range(12):
        z = ed.video(src, joints)
    np.testing.assert_array_equal(z, ref.idle)
    # H world +Y corresponds to video world +X at startup.
    ed.reset()
    for _ in range(50):
        ed.video(src, joints, [.2, 0.], xy=[3., 1.], yaw=np.pi/2, feedback=True)
    for _ in range(20):
        ed.video(src, joints, xy=[3., 1.2], yaw=np.pi/2, feedback=True)
    np.testing.assert_allclose(ed.offset, [.2, 0.], atol=1e-8)
    np.testing.assert_allclose(ed.cmd, 0., atol=1e-8)
    for _ in range(5):
        ed.video(src, joints, feedback=True)
    with np.testing.assert_raises(ValueError):
        ed.video(src, joints, feedback=True)
    ed.reset()
    for side in range(2):
        palms = np.zeros((2, 3))
        palms[side, 2] = .10
        ed.reset()
        for _ in range(50):
            z = ed.video(src, joints, palms=palms)
            assert not np.array_equal(z, ref.idle)
            np.testing.assert_array_equal(ed.dq.reshape(2, 7)[1-side], 0.)
            assert np.all(q[22:]+ed.dq <= ed.hi) and np.all(q[22:]+ed.dq >= ed.lo)
            assert np.max(np.abs(ed.dq)) <= .580001
        assert ed.ik_error[side] < .045
        for _ in range(40):
            z = ed.video(src, joints)
        np.testing.assert_array_equal(z, ref.idle)
    for _ in range(35):
        z = ed.video(src, joints, palms=[[.03, .02, .12], [.02, -.02, .12]],
                     velocity=[.1, .05])
    assert all(np.linalg.norm(ed.dq.reshape(2, 7), axis=1) > .03)
    json.dumps(ed.metrics(), allow_nan=False)
    np.testing.assert_array_equal(ed.video(src, joints, enabled=False), ref.idle)
    assert not ed.dq.any() and not ed.prev.any() and not ed.palms.any()
    for k in saved:
        np.testing.assert_array_equal(src[k], saved[k])
    print("VideoEditor CPU checks passed", mj.__version__)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--asset-root", type=Path)
    check(p.parse_args().asset_root)
