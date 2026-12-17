"""Build a model-specific FB command bank from RoboJuDo rollouts or verified clips."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .run_ufo_tasks import Simulator, mj, parse, torch, use_task_mujoco
else:
    from run_ufo_tasks import Simulator, mj, parse, torch, use_task_mujoco
from robojudo.tasks.p0_fb import FBCommands, NAMES, TARGETS


def settings(model, root):
    torch.set_num_threads(1)
    use_task_mujoco(require_h=True)
    args = ['walk', '--model', model, '--feedback', 'h', '--target', '1', '0', '--seconds', '4']
    if root:
        args += ['--asset-root', str(root)]
    return parse(args)


def snapshot(encoder, q, v):
    """Offline only. Recover post-step kinematics, not controller feedback."""
    obs = encoder.features(q)
    m, data = encoder.m, encoder.work
    data.qvel[:] = v
    mj.mj_forward(m, data)
    state = obs['state'][0]
    state[29:58] = v[6:]
    state[61:64] = .25*v[3:6]
    f = data.xmat[encoder.body_ids[0]].reshape(3, 3)[:2, 0]
    c, s = f/np.linalg.norm(f)
    heading = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    linear, angular = np.empty((31, 3)), np.empty((31, 3))
    jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
    for i, body in enumerate(encoder.body_ids):
        mj.mj_jacBody(m, data, jp, jr, int(body))
        linear[i], angular[i] = jp @ v, jr @ v
    # Virtual head is 35 cm above the torso in torso coordinates.
    head = data.xpos[encoder.torso] + .35*data.xmat[encoder.torso].reshape(3, 3)[:, 2]
    mj.mj_jac(m, data, jp, jr, head, encoder.torso)
    linear[-1], angular[-1] = jp @ v, jr @ v
    priv = obs['privileged_state'][0]
    priv[277:370] = (linear @ heading.T).ravel()
    priv[370:] = (angular @ heading.T).ravel()
    return obs


def collect(sim, args, directory, requested):
    """Re-use the existing waypoint, H, paired yaw and guard chain unmodified."""
    for name, v in zip(NAMES, TARGETS):
        if name not in requested:
            continue
        folder = directory/name
        folder.mkdir()
        args.target = (2.*v).tolist()
        result = sim.run(args, folder)
        (folder/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        if (result['fall'] is not None or result['nonfoot'] or result['collisions'] or
                result['air_ms'] >= 80 or result['max_limit_rad'] > 0):
            raise RuntimeError(f'unsafe sampling trajectory {name}, inspect {folder}')
        with np.load(folder/'execution.npz', allow_pickle=False) as trace:
            qs, vs = trace['qpos'], trace['qvel']
            valid = trace['h_status'][:, 0].astype(bool)
            print(name, 'valid frames', int(valid.sum()), 'of', len(qs), flush=True)
            for q, vel in zip(qs[valid], vs[valid]):
                yield snapshot(sim.encoder, q, vel)


def clips(root):
    manifest = json.loads((root/'clips.json').read_text())
    for label in ['Loop_Forward_Walk_001', 'Loop_Backward_Walk_001', 'Sideway_Walk_Left_001',
                  'Sideway_Walk_Right_001', 'Idle_Left_001']:
        for subject in ['A017', 'A018']:
            name = f'{label}__{subject}'
            meta, path = manifest[name], root/(name+'.npz')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not meta['train'] or meta['sha256'] != digest:
                raise ValueError(f'invalid training clip {name}')
            print(name, digest, flush=True)
            with np.load(path, allow_pickle=False) as data:
                valid = data['valid']
                if valid.dtype != np.bool_ or valid.ndim != 1 or not valid.any():
                    raise ValueError(f'invalid observation mask {name}')
                yield {'state': data['state'][valid], 'privileged_state': data['priv'][valid]}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--model', choices=['stable', '192m'], required=True)
    p.add_argument('--asset-root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--clips', type=Path, help='optional server-side clips02 directory')
    a = p.parse_args()
    if a.out.suffix != '.npz' or a.out.exists():
        p.error('--out must name a new .npz file')
    directory = a.out.with_suffix('.records')
    directory.mkdir(exist_ok=False, parents=True)
    args = settings(a.model, a.asset_root)
    sim = Simulator(args)
    frames = list(clips(a.clips)) if a.clips else []
    # Source labels are not a guarantee of *body-frame* velocity coverage.
    requested = list(NAMES)
    if frames:
        velocities = np.concatenate([x['privileged_state'][:, 277:279] for x in frames])
        requested = [name for name, v in zip(NAMES, TARGETS)
                     if np.count_nonzero(np.linalg.norm(velocities-v, axis=1) <= .18) < 10]
    frames.extend(collect(sim, args, directory, requested))
    obs = {k: np.concatenate([f[k] for f in frames]) for k in ['state', 'privileged_state']}
    bank, stats = FBCommands.infer(sim.encoder.backward, sim.actor.backward_sha256, obs)
    bank.save(a.out)
    FBCommands.load(a.out, sim.actor.backward_sha256)
    stats.update(model=a.model, actor=sim.actor.actor_sha256, backward=sim.actor.backward_sha256,
                 yaw_step=sim.actor.selected_step, names=NAMES, source=str(a.clips or 'RoboJuDo H simulation'),
                 simulation_commands=requested,
                 sha256=hashlib.sha256(a.out.read_bytes()).hexdigest())
    (directory/'bank.json').write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
