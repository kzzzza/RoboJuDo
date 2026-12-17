"""Pure NumPy tests for FB inference. No robot or downloaded bank needed."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'robojudo'/'tasks'))
from p0_fb import FBCommands, TARGETS, goal_inference, reward_inference


class Backward:
    def get_inputs(self):
        return [SimpleNamespace(shape=[1, 64])]

    def run(self, names, obs):
        assert names == ['z'] and obs['state'].shape == (1, 64)
        return [obs['privileged_state'][:, :256]]


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.b = Backward()
        self.obs = dict(state=np.zeros((5, 64), np.float32), privileged_state=np.eye(5, 463, dtype=np.float32))
        self.obs['privileged_state'][:, 277:279] = TARGETS
        self.bank, _ = FBCommands.infer(self.b, '1'*64, self.obs)

    def test_two_tasks_and_weights(self):
        goal = goal_inference(self.b, self.obs)
        np.testing.assert_array_equal(goal, 16*np.eye(5, 256))
        rewards = np.array([[1, 0], [1, 1], [0, -2], [0, 0], [0, 0]])
        weights = np.arange(1, 6)
        vec = (rewards*weights[:, None]).T @ goal
        expected = 16*vec/np.linalg.norm(vec, axis=1, keepdims=True)
        np.testing.assert_allclose(reward_inference(self.b, self.obs, rewards, weights), expected, atol=1e-6)

    def test_bank_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bank.npz'
            self.bank.save(path)
            loaded = FBCommands.load(path, '1'*64)
            self.assertEqual(loaded.names, ('forward', 'backward', 'left', 'right', 'idle'))
            with self.assertRaises(ValueError):
                FBCommands.load(path, '2'*64)
            with self.assertRaises(FileExistsError):
                self.bank.save(path)
            with np.load(path, allow_pickle=False) as src:
                bad = dict(src)
            bad['z'][0] *= -1.
            np.savez(path, **bad)
            with self.assertRaises(ValueError):
                FBCommands.load(path, '1'*64)

    def test_interpolation(self):
        ref = self.bank.command('forward', 'goal')
        other = self.bank.command('left', 'goal')
        np.testing.assert_array_equal(self.bank.command('left', 'goal', ref, 0), ref)
        np.testing.assert_array_equal(self.bank.command('left', 'goal', ref, 1), other)
        np.testing.assert_allclose(self.bank.command('left', 'goal', ref, .5), (ref+other)/np.sqrt(2))
        with self.assertRaises(ValueError):
            self.bank.command('left', 'goal', -other, .5)
        for weight in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                self.bank.command('forward', 'reward', ref, weight)

    def test_bad_data(self):
        for reward in [np.zeros(5), [1., 2.], np.full(5, np.inf)]:
            with self.assertRaises(ValueError):
                reward_inference(self.b, self.obs, reward)
        self.obs['state'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            goal_inference(self.b, self.obs)
        with self.assertRaises(ValueError):
            self.bank.command('jump')


if __name__ == '__main__':
    unittest.main()
