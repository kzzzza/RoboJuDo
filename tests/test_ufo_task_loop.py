"""Headless G1-H integration tests. Run as a separate process.

python tests/test_ufo_task_loop.py --asset-root <offline-assets> --out <new-dir>
The launcher isolates the robot packages from DDS and workstation imports.
"""
import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


def options(name, task="walk", feedback="h", model="stable"):
    goal = (["--target", "1", "0", "--seconds", "1"] if task == "walk"
            else ["--left", ".36", ".18", ".17", "--seconds", "1.6"])
    return cli.parse([task, "--model", model, "--feedback", feedback,
                      "--asset-root", str(args.asset_root), "--out", str(args.out / name), *goal])


def sample(loop, n):
    t = n / 200.
    return SensorSample(t, t, loop.start[7:].copy(), np.zeros(29), np.zeros(3),
                        np.array([0., 0., 9.81]))


def unsupported(indices):
    """Drop support after native inference, leaving the H stream and clock intact."""
    original = G1H.step

    def step(h, t, *inputs):
        info = original(h, t, *inputs)
        # The last stationary calibration sample has H time 0.195 s.
        if round(200 * (t - .195)) in indices:
            # Poison pose fields so a controller using these estimates cannot pass.
            return dict(info, valid=False, status=2, p=np.full(3, np.nan),
                        v=np.full(3, np.nan), R=np.full((3, 3), np.nan))
        return info

    return patch.object(G1H, "step", step)


@unittest.skipUnless(__name__ == "__main__", "run separately with --asset-root and --out")
class TaskLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = cli.Simulator(options("setup"))

    def session(self, task="walk"):
        a = options("setup", task)
        loop = TaskLoop(self.sim, self.sim.home(a), a)
        self.addCleanup(loop.close)
        loop.calibrate(sample(loop, n) for n in range(-199, 1))
        self.assertTrue(loop.info["valid"])
        return loop, np.array(a.target) if loop.walk else loop.hand.goal.copy()

    def check_latched(self, loop, goal):
        self.assertTrue(loop.failed)
        with self.assertRaises(RuntimeError):
            loop.feed(sample(loop, round(loop.last_raw.timestamp * 200) + 1))
        with self.assertRaises(RuntimeError):
            loop.command(goal)

    def test_camera_demo_layout(self):
        root = args.out.resolve() / 'repo'
        with patch.object(cli, 'ROOT', root), patch.object(cli, 'datetime') as now:
            now.now.return_value.strftime.return_value = '20261217_163000'
            first = cli._reserve(cli.parse(['walk', '--target', '1', '0']))
            (first / 'control.log').write_text('baseline')
            second = cli._reserve(cli.parse(['hand', '--left', '.36', '.18', '.17']))
            self.assertEqual(first.parent, root / '.local/camera_demo')
            self.assertRegex(first.name, r'^run_20261217_163000_[0-9]+$')
            self.assertEqual(second.name, first.name + '_01')
            self.assertEqual((first / 'control.log').read_text(), 'baseline')
            third = cli._reserve(cli.parse(['walk', '--target', '1', '0', '--output', 'another']))
            self.assertEqual(third.parent, root / 'another')
            with self.assertRaises(FileExistsError):
                cli._reserve(cli.parse(['walk', '--target', '1', '0', '--out', str(first)]))

    def test_no_oracle_in_h(self):
        c, goal = self.session()
        with self.assertRaisesRegex(ValueError, "feedback source"):
            c.command(goal, oracle=(c.start[:3], np.eye(3)))
        self.assertEqual(c.k, 0)
        self.check_latched(c, goal)

    def test_stream_faults(self):
        for fault in ("gap", "duplicate", "nan"):
            with self.subTest(fault=fault):
                c, goal = self.session()
                c.command(goal)
                s = sample(c, {"gap": 2, "duplicate": 0, "nan": 1}[fault])
                if fault == "nan":
                    s.gyro[0] = np.nan
                with self.assertRaises(EstimatorFault):
                    c.feed(s)
                self.check_latched(c, goal)

    def test_early_command(self):
        c, goal = self.session()
        c.command(goal)
        for n in range(1, 4):
            c.feed(sample(c, n))
        with self.assertRaisesRegex(RuntimeError, "incomplete control tick"):
            c.command(goal)
        self.check_latched(c, goal)

    def test_support_returns_before_control(self):
        for task in ("walk", "hand"):
            with self.subTest(task=task):
                c, goal = self.session(task)
                c.command(goal)
                with unsupported({2, 3}):
                    for n in range(1, 5):
                        c.feed(sample(c, n))
                        self.assertEqual(c.estimate() is None, n in (2, 3))
                z, applied = c.command(goal)
                self.assertTrue(np.isfinite(np.r_[z, applied]).all())
                self.assertEqual((c.k, c.bad, c.degraded), (2, 0, 0))

    def test_walk_decay_and_cutoff(self):
        for recover in (True, False):
            with self.subTest(recover=recover):
                c, goal = self.session()
                c.command(goal)
                initial = c.walk.cmd.copy()
                self.assertGreater(np.linalg.norm(initial), 0.)
                changed = -goal
                with unsupported(range(4, 21 if recover else 25)):
                    for tick in range(1, 7):
                        for n in range(4 * tick - 3, 4 * tick + 1):
                            c.feed(sample(c, n))
                        if tick == 6:
                            break
                        self.assertIsNone(c.estimate())
                        z, applied = c.command(changed)
                        self.assertTrue(np.isfinite(np.r_[z, applied]).all())
                        np.testing.assert_allclose(c.walk.cmd, initial * .55 ** tick)
                        np.testing.assert_array_equal(c.walk.target, goal)
                        self.assertIsNone(c.walk.last)
                        self.assertEqual((c.bad, c.degraded), (tick, tick))
                if recover:
                    c.command(changed)
                    np.testing.assert_array_equal(c.walk.target, changed)
                    self.assertEqual((c.bad, c.degraded, c.max_bad), (0, 5, 5))
                else:
                    with self.assertRaisesRegex(RuntimeError, "more than five"):
                        c.command(changed)
                    self.assertEqual(c.k, 6)
                    self.check_latched(c, changed)

    def test_palm_halts_on_first_bad_tick(self):
        c, goal = self.session("hand")
        c.command(goal)
        with unsupported({4}):
            for n in range(1, 5):
                c.feed(sample(c, n))
        with self.assertRaisesRegex(RuntimeError, "support lost during a palm"):
            c.command(goal)
        self.assertEqual(c.k, 1)
        self.check_latched(c, goal)

    def test_failed_episode_keeps_prefix(self):
        a = options("hand-fault", "hand")
        with unsupported({8}), self.assertRaisesRegex(RuntimeError, "support lost during a palm"):
            cli.run(a, self.sim)
        self.assertIn("support lost", (a.out / "failure.txt").read_text())
        self.assertIn("support lost", (a.out / "control.log").read_text())
        for name in ("summary.json", "execution.npz", "control_metrics.json"):
            self.assertFalse((a.out / name).exists())
        with np.load(a.out / "partial.npz") as trace:
            self.assertEqual(trace["qpos"].shape, (2, 36))
            self.assertEqual(trace["applied"].shape, (2, 29))
            self.assertTrue(np.isfinite(trace["applied"]).all())
            self.assertGreater(len(trace["goal"]), 2)
            np.testing.assert_allclose(trace["sensors"][:, 0], np.arange(1, 9) / 200.)
            self.assertFalse(trace["h_valid"][-1])

    def test_truth_shadow_trajectories(self):
        for model in ("stable", "192m"):
            with self.subTest(model=model):
                truth = options(model + "-truth", feedback="truth", model=model)
                shadow = options(model + "-shadow", feedback="shadow", model=model)
                sim = self.sim if model == "stable" else cli.Simulator(truth)
                for a in (truth, shadow):
                    result = cli.run(a, sim)
                    self.assertEqual(result["steps"], 50)
                    metrics = json.loads((a.out / "control_metrics.json").read_text())
                    self.assertEqual(metrics["policy_steps"], 50)
                    self.assertEqual(metrics["feedback"], a.feedback)
                    self.assertEqual(metrics["policy_version"], a.model)
                    self.assertAlmostEqual(metrics["control_timing"]["compute_p99_s"] * 1000,
                                           result["control_p99_ms"])
                    self.assertIn("task=walk", (a.out / "control.log").read_text())
                with np.load(truth.out / "execution.npz") as x, np.load(shadow.out / "execution.npz") as y:
                    self.assertEqual(x["estimate"].size, 0)
                    self.assertEqual(y["estimate"].shape, (50, 3))
                    self.assertEqual(x["sensors"].shape[0], 200)
                    for key in ("initial", "goal", "qpos", "qvel", "yaw", "foot", "z",
                                "z_actor", "action", "applied", "sensors"):
                        self.assertTrue(np.isfinite(x[key]).all(), key)
                        np.testing.assert_array_equal(x[key], y[key], err_msg=key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_ufo_tasks as cli
    from robojudo.estimation.sensor_stream import EstimatorFault, SensorSample
    from robojudo.tasks.runtime import G1H, TaskLoop

    cli.torch.set_num_threads(1)
    cli.torch.set_num_interop_threads(1)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
