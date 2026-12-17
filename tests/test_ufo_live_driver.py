"""Run with --asset-root from a fresh process, without a window or a physical gamepad."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


def drive(mode='joystick'):
    loop = SimpleNamespace(start=np.zeros(36), walk=True, encoder=lambda v, w: np.r_[v, w])
    return LiveDriver(loop, mode)


def tick(driver, axes=(0.,)*3, yaw=0., xy=(0., 0.), **packet):
    goal = driver.step(dict(axes=axes, position=(*xy, .80), **packet))
    walk = driver.loop.walk
    walk.set_target(goal)
    return walk.update(xy, yaw)


@unittest.skipUnless(__name__ == '__main__', 'use --asset-root')
class VelocityTests(unittest.TestCase):
    def test_direct_body_axes_and_slew(self):
        for axis in range(3):
            for sign in (-1, 1):
                d = drive()
                with self.subTest(axis=axis, sign=sign):
                    last = np.zeros(3)
                    for i in range(20):
                        cmd = tick(d, np.eye(3)[axis]*sign, yaw=np.pi/2)
                        self.assertLessEqual(np.linalg.norm((cmd-last)[:2]), .076001)
                        self.assertLessEqual(abs((cmd-last)[2]), .060001)
                        self.assertGreater(sign*cmd[axis], 0.)
                        last = cmd
                    if axis == 2:
                        self.assertGreater(sign*d.loop.walk.yaw_offset, 0.)
                    else:
                        self.assertAlmostEqual(cmd[axis], sign*.78)
                    for _ in range(20):
                        cmd = tick(d, yaw=np.pi/2, stop=True)
                    np.testing.assert_allclose(cmd, 0., atol=1e-9)

    def test_analog_and_release(self):
        d = drive()
        for i in range(22):
            cmd = tick(d, [.5, 0., 0.])
        np.testing.assert_allclose(cmd, [.39, 0., 0.])
        for i in range(22):
            cmd = tick(d, [1., -1., 0.], boost=True)
        self.assertAlmostEqual(np.linalg.norm(cmd), .87)
        for i in range(22):
            cmd = tick(d, xy=(.8, .1))
        np.testing.assert_allclose(cmd, 0., atol=1e-9)
        np.testing.assert_array_equal(d.goal, [.8, .1])
        self.assertLess(tick(d, xy=(.9, .1))[0], 0.)
        with self.assertRaises(ValueError):
            tick(d, [0., np.nan, 0.])

    def test_keyboard_and_turn_limit(self):
        d = drive('keyboard')
        for _ in range(150):
            cmd = tick(d, keys=['D', 'Q'])
        self.assertLess(cmd[1], 0.)
        self.assertGreater(cmd[2], 0.)
        self.assertLessEqual(d.loop.walk.yaw_offset, .421)
        for _ in range(20):
            cmd = tick(d, keys=['W', 'Q'], focused=False)
        np.testing.assert_allclose(cmd, 0., atol=1e-9)

    def test_waypoint_cancel_while_unsupported(self):
        d = drive('mouse')
        tick(d, point=[1., -.2])
        d.step(dict(position=None))
        np.testing.assert_array_equal(d.goal, [1., -.2])
        tick(d, point=[-.2, .77])
        np.testing.assert_array_equal(d.goal, [-.2, .77])
        d.step(dict(position=None, stop=True, point=[5., .5]))
        tick(d, xy=(.23, .11))
        np.testing.assert_array_equal(d.goal, [.23, .11])
        self.assertFalse(d.loop.walk.pointing)
        self.assertTrue(d.loop.walk.cancelled)


@unittest.skipUnless(__name__ == '__main__', 'use --asset-root')
class PalmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = cli.parse(['hand', '--left', '.36', '.18', '.17', '--right', '.33', '-.21', '.12',
                              '--asset-root', str(options.asset_root)])
        cls.sim = cli.Simulator(cls.args)

    def session(self, sides=('left', 'right'), frame='torso'):
        self.args.sides = sides
        self.args.frame = frame
        loop = TaskLoop(self.sim, self.sim.home(self.args), self.args)
        self.addCleanup(loop.close)
        return LiveDriver(loop, 'mouse')

    def apply(self, driver, **packet):
        hand = driver.loop.hand
        goal = driver.step(packet)
        self.assertLessEqual(np.linalg.norm(goal-hand.goal, axis=1).max(), .005001)
        # Perfect synthetic tracking isolates the input filter and both IK checks.
        measured = hand.neutral.copy()
        measured[hand.selected] = hand.goal
        z = hand.from_feedback(goal, measured)
        self.assertAlmostEqual(float(np.linalg.norm(z)), 16., places=3)
        return goal

    def test_select_drag_reset(self):
        for frame in ('torso', 'world'):
            d = self.session(frame=frame)
            anchor = d.loop.hand.anchor
            p = self.apply(d, keys=['1', 'W'])
            np.testing.assert_allclose(p - anchor, [[.005, 0., 0.], [0., 0., 0.]], atol=1e-9)
            q = self.apply(d, keys=['2'], drag=[0., 0., .6])
            np.testing.assert_allclose(q - p, [[0., 0., 0.], [0., 0., .005]], atol=1e-9)
            r = self.apply(d, keys=['3', 'E'])
            np.testing.assert_allclose(r - q, [[0., 0., .005]]*2, atol=1e-9)
            np.testing.assert_array_equal(self.apply(d, keys=['W'], stop=True), r)
            self.apply(d, keys=['R'])
            self.apply(d)
            np.testing.assert_allclose(d.loop.hand.goal, anchor)

    def test_single_palm_boundary(self):
        for side in ['left', 'right']:
            d = self.session(sides=(side,))
            for _ in range(200):
                current = self.apply(d, keys=['W'])
                if 'LIMIT' in d.status:
                    break
            self.assertIn('LIMIT', d.status)
            held = self.apply(d, keys=['W'])
            np.testing.assert_array_equal(held, current)
            backed = self.apply(d, keys=['S'])
            self.assertLess(backed[0, 0], held[0, 0])
            with self.assertRaises(ValueError):
                d.step(dict(drag=[np.inf, 0., 0.]))


def probe(directory, model):
    """Exercise held keys at and beyond the reachable volume in physical simulation."""
    import json
    from unittest.mock import patch
    from robojudo.tasks import sim
    a = cli.parse(['hand', '--model', model, '--feedback', 'h',
                   '--left', '.36', '.18', '.17', '--right', '.33', '-.21', '.12',
                   '--asset-root', str(options.asset_root), '--out', str(directory/model)])
    robot = cli.Simulator(a)
    original = TaskLoop.command
    commands = [] if not options.inputs else [
        json.loads(line)['command'] for line in options.inputs.read_text().splitlines()]
    failures = []
    cases = ['replay'] if commands else options.keys
    for key in cases:
        a.out = directory / f'{model}_{key}'
        trace = []
        tasks = {}
        def targets(loop, args):
            tasks['driver'] = LiveDriver(loop, 'keyboard')
            length = len(commands)+150 if commands else 280
            return np.repeat(loop.hand.anchor[None], length, axis=0)

        def command(loop, goal, *, oracle=None):
            i = len(trace)
            driver = tasks['driver']
            keys = [key] if i < 110 else ['R'] if i == 125 else []
            packet = dict(keys=keys)
            if commands:
                packet = commands[i] if i < len(commands) else dict(keys=['R'] if i == len(commands) else [])
            goal[:] = driver.step(packet)
            trace.append([i, driver.status, np.linalg.norm(goal - loop.hand.anchor, axis=1).tolist()])
            result = original(loop, goal, oracle=oracle)
            trace[-1].append(bool(loop.hand.limited))
            return result

        try:
            with patch.object(sim, 'targets', targets), patch.object(TaskLoop, 'command', command):
                row = cli.run(a, robot)
            print(model, key, 'steps', len(trace), 'limits', sum('LIMIT' in r[1] for r in trace),
                  'reduced', sum(r[3] for r in trace),
                  'reach', round(max(r[2][0] for r in trace), 3), 'reset', round(trace[-1][2][0], 3),
                  'motion', row['motion_ok'], 'hits', row['collisions'], 'feet cm', round(row['foot_cm'], 2),
                  'rms cm', np.round(row['rms_cm'], 2), 'p99 ms', round(row['control_p99_ms'], 1))
            if not row['motion_ok'] or max(trace[-1][2]) > .001:
                failures.append(key)
        except Exception as exc:
            failures.append(key)
            print(model, key, 'failed', len(trace), repr(exc), trace[-1:] if trace else [])
        finally:
            (a.out/'driver.json').write_text(json.dumps(trace, indent=2))
    if failures:
        raise SystemExit('Failed physical probes ' + ', '.join(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--keys', choices=tuple('WDQEAS'), nargs='+', default=list('WDQEAS'))
    parser.add_argument('--model', choices=['stable','192m'], default='stable')
    options = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import run_ufo_tasks as cli
    from robojudo.tasks.live_driver import LiveDriver
    from robojudo.tasks.runtime import TaskLoop
    cli.torch.set_num_threads(1)
    cli.torch.set_num_interop_threads(1)
    if options.probe:
        options.probe.mkdir()
        probe(options.probe, options.model)
    else:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
