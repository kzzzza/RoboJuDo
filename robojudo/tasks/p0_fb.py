"""Frozen UFO goal/reward inference. No hardware, torch, replay or training dependency."""
import hashlib
from pathlib import Path
import re
import numpy as np


NAMES = ('forward', 'backward', 'left', 'right', 'idle')
TARGETS = np.array([[.5, 0], [-.5, 0], [0, .5], [0, -.5], [0, 0]], dtype=np.float32)
TARGETS.setflags(write=False)
_SCHEMA = 'ufo-fb-v1-64-463-256'
_METHODS = ('goal', 'reward')


def _project(z):
    z = np.asarray(z, dtype=np.float32)
    if z.ndim < 1 or z.shape[-1] != 256 or not np.isfinite(z).all():
        raise ValueError('expected finite B output with 256 components')
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-6):
        raise ValueError('cannot normalize a degenerate FB command')
    return z * (16. / norm)


def _encode(backward, obs):
    """ONNX B already includes the training observation statistics."""
    state = np.asarray(obs['state'], np.float32)
    priv = np.asarray(obs['privileged_state'], np.float32)
    if (state.ndim != 2 or state.shape[1] != 64 or len(state) == 0 or
            priv.shape != (len(state), 463) or not np.isfinite(state).all() or
            not np.isfinite(priv).all()):
        raise ValueError('expected aligned finite [N,64] and [N,463] B inputs')
    # Older export variants may use a fixed batch of one.
    batch = backward.get_inputs()[0].shape[0]
    if isinstance(batch, int) and batch != 1:
        raise ValueError('unsupported fixed batch size')
    step = 1 if batch == 1 else 128
    chunks = []
    for i in range(0, len(state), step):
        feed = {'state': state[i:i+step], 'privileged_state': priv[i:i+step]}
        z = backward.run(['z'], feed)[0]
        if z.shape != (len(feed['state']), 256) or not np.isfinite(z).all():
            raise ValueError('invalid B output')
        chunks.append(z)
    return np.concatenate(chunks, axis=0)


def goal_inference(backward, obs):
    """Return [N,256] projected goals from single-frame next observations."""
    return _project(_encode(backward, obs))


def _reward_z(features, reward, weight):
    n = len(features)
    r = np.asarray(reward, np.float32)
    if r.ndim == 1:
        r = r[:, None]
    if r.ndim != 2 or r.shape[0] != n or not r.shape[1] or not np.isfinite(r).all():
        raise ValueError('expected aligned finite [N,K] rewards')
    if weight is not None:
        w = np.asarray(weight, np.float32)
        if w.ndim == 1:
            w = w[:, None]
        if w.shape not in ((n, 1), r.shape) or not np.isfinite(w).all():
            raise ValueError('expected finite [N,1] or [N,K] weights')
        r = r * w
    return _project(r.T @ features)


def reward_inference(backward, obs, reward, weight=None):
    """UFO reward_inference, z = project((reward * weight).T @ B(next_obs))."""
    return _reward_z(_encode(backward, obs), reward, weight)


def _fingerprint(sha):
    if not isinstance(sha, str) or not re.fullmatch('[a-f0-9]{64}', sha):
        raise ValueError('expected paired backward SHA-256')
    return sha


class FBCommands:
    """Offline translations, paired by verified B. Never opened by the default path."""
    names = NAMES

    def __init__(self, backward_sha256, values):
        self.backward_sha256 = _fingerprint(backward_sha256)
        z = np.asarray(values)
        if (z.shape != (2, len(NAMES), 256) or z.dtype != np.float32 or
                not np.allclose(np.linalg.norm(z, axis=-1), 16., rtol=1e-5)):
            raise ValueError('invalid FB bank shape, dtype or norm')
        self._z = z.copy()
        self._z.setflags(write=False)

    @classmethod
    def infer(cls, backward, backward_sha256, obs):
        """Select velocity goals and fit Gaussian velocity rewards on the same frames."""
        features = _encode(backward, obs)
        velocity = np.asarray(obs['privileged_state'], np.float32)[:, 277:279]
        error = np.linalg.norm(velocity[:, None, :] - TARGETS[None, :, :], axis=-1)
        nearest = error.argmin(axis=0)
        residual = error.min(axis=0)
        if np.max(residual) > .35:
            raise ValueError(f'insufficient observed velocity coverage, nearest errors {residual}')
        reward = np.exp(-.5 * (error / .18)**2)
        z = np.stack((_project(features[nearest]), _reward_z(features, reward, None)))
        stats = dict(frames=len(velocity), nearest=nearest.tolist(), nearest_mps=residual.tolist(),
                     support_within_018mps=(error <= .18).sum(axis=0).tolist())
        return cls(backward_sha256, z), stats

    def _digest(self):
        header = (_SCHEMA + self.backward_sha256).encode()
        return hashlib.sha256(header + self._z.tobytes()).hexdigest()

    def save(self, path):
        with Path(path).open('xb') as stream:
            np.savez(stream, schema=_SCHEMA, names=NAMES, targets=TARGETS, z=self._z,
                     backward=self.backward_sha256, digest=self._digest())

    @classmethod
    def load(cls, path, backward_sha256):
        with np.load(path, allow_pickle=False) as src:
            if (src['schema'].item() != _SCHEMA or src['names'].tolist() != list(NAMES) or
                    not np.array_equal(src['targets'], TARGETS) or
                    src['backward'].item() != _fingerprint(backward_sha256)):
                raise ValueError('wrong FB bank version or backward model')
            result = cls(backward_sha256, src['z'])
            if src['digest'].item() != result._digest():
                raise ValueError('FB bank checksum mismatch')
            return result

    def command(self, name, method='reward', reference=None, weight=1.):
        """Return a fresh vector. Mixed commands require the paired reference z."""
        if name not in NAMES or method not in _METHODS:
            raise ValueError('unknown FB task or inference method')
        weight = float(weight)
        if not 0. <= weight <= 1.:
            raise ValueError('weight must be in [0,1]')
        z = self._z[_METHODS.index(method), NAMES.index(name)]
        if reference is None:
            if weight != 1.:
                raise ValueError('mixing requires reference z')
            return z.copy()
        ref = np.asarray(reference, np.float32)
        if ref.shape != (256,) or not np.isclose(np.linalg.norm(ref), 16., rtol=1e-3):
            raise ValueError('expected 256-dimensional paired reference with norm 16')
        if weight == 0.:
            return ref.copy()
        if weight == 1.:
            return z.copy()
        return _project((1. - weight)*ref + weight*z)
