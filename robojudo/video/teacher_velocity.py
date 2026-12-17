"""Opt-in causal velocity ablations on the live 30 Hz Teacher endpoint only."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def velocity_options(*, joint=False, angular=False, valid_dt=False):
    """Keep only explicit switches so the default uses the original FK/B path."""
    switches = dict(joint=joint, angular=angular, valid_dt=valid_dt)
    for name, enabled in switches.items():
        if not isinstance(enabled, bool):
            raise ValueError(f"Teacher {name} must be a boolean")
    return {name: True for name, enabled in switches.items() if enabled}


def _intervals(times, valid, prefix_age, observed):
    """Map each grid interval to its bounding real samples, skipping held slots."""
    n = len(times)
    valid = np.asarray(valid)
    if valid.shape != (n,) or valid.dtype != np.bool_ or not valid[-1]:
        raise ValueError("valid must be a bool mask ending on a real sample")
    if (not isinstance(prefix_age, (int, np.integer)) or not 0 <= prefix_age < n
            or (valid[0] and prefix_age)):
        raise ValueError("invalid prefix_age")
    # Row zero is either real, a held observation from before the window,
    # or startup padding identical to the first real observation.
    knots = np.r_[0, np.flatnonzero(valid[1:]) + 1]
    durations = np.diff(times[knots])
    durations[0] += prefix_age / 30
    if observed is not None:
        # The 30 Hz sampling grid is used only for smoothing. The two real
        # measurements may be several nonuniform camera intervals apart.
        stamps = np.asarray(observed, dtype=float)
        if stamps.shape != times.shape or not np.isfinite(stamps).all():
            raise ValueError("invalid capture clock")
        durations = np.diff(stamps[knots])
        if np.any(durations <= 0):
            raise ValueError("capture timestamps must increase")
        # Reads after buffering can arrive in a burst. Bound the derived
        # speed to the equivalent of at most 60 distinct observations/s.
        durations = np.maximum(durations, 1 / 60)
    return knots, durations, np.diff(knots)


def endpoint_observations(adapter, raw, times, *, joint=False, angular=False,
                          valid_dt=False, valid=None, prefix_age=0, observed=None):
    """Return [1,64] and [1,463]. Inputs follow StateAdapter, last pose real.

    valid marks processed samples, not startup padding or holds. prefix_age
    counts preceding ticks since row zero was acquired when it is a hold.
    observed uses camera capture or video PTS, repeated during holds.
    If absent, fall back to logical samples. Never use inference duration.
    """
    times = np.asarray(times, dtype=float)
    if times.shape != (50,) or not np.allclose(np.diff(times), 1 / 30):
        raise ValueError("expected 50 timestamps on the teacher 30 Hz grid")
    if not (joint or angular or valid_dt):
        state, priv = adapter.observations(raw, times)
        return state[-1:], priv[-1:]
    if valid_dt:
        knots, dt, spans = _intervals(times, valid, prefix_age, observed)
    else:
        knots, dt, spans = np.arange(50), np.diff(times), np.ones(49, int)

    # Exactly one adapter/FK pass. Reuse the mapped joints and world poses.
    state, priv, diag = adapter.observations(raw, times, diagnostics=True)
    s, p = state[-1:].copy(), priv[-1:].copy()
    q = diag["q"][knots]
    dq = np.repeat(np.diff(q, axis=0) / dt[:, None], spans, axis=0)
    s[0, 29:58] = dq[-1 if joint else -2]
    if angular or valid_dt:
        root = Rotation.from_quat(diag["body_quat"][-1, 0])
        forward = root.apply([1., 0., 0.])
        local = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))

        # Only the last nine rows influence the endpoint (sigma=2, truncate=4).
        # Compute each relevant world rotation delta once, even for long holds.
        ids = np.repeat(np.arange(len(dt)), spans)[-8:]
        first = ids[0]
        r = diag["body_quat"][knots[first:]]
        a = Rotation.from_quat(r[1:].reshape(-1, 4))
        b = Rotation.from_quat(r[:-1].reshape(-1, 4))
        rates = (a * b.inv()).as_rotvec().reshape(-1, 31, 3) / dt[first:, None, None]
        omega = rates[ids - first]
        terminal = omega[-1:] if angular else np.zeros_like(omega[-1:])
        w = gaussian_filter1d(np.concatenate((omega, terminal)), 2, axis=0, mode="nearest")[-1]
        s[0, 61:64] = root.inv().apply(w[0]) * .25
        p[0, 370:] = local.apply(w).ravel()
        if valid_dt:
            # Average adjacent interval slopes as gradient does on a uniform
            # grid. Do not change positions, held history or emitted timestamps.
            delta = np.diff(diag["body_pos"][knots], axis=0)
            slopes = np.repeat(delta / dt[:, None, None], spans, axis=0)
            v = np.concatenate(((slopes[-9:-1] + slopes[-8:]) / 2, slopes[-1:]))
            speed = gaussian_filter1d(v, 2, axis=0, mode="nearest")[-1]
            p[0, 277:370] = local.apply(speed).ravel()
    if not np.isfinite(s).all() or not np.isfinite(p).all():
        raise ValueError("invalid teacher endpoint velocity")
    return s, p
