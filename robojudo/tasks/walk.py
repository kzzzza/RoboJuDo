"""Closed-loop, command-only locomotion through the paired UFO B and Actor."""
import numpy as np
from .reference import vector


class VelocityEncoder:
    """Generate the body velocity field from a neutral FK reference."""
    def __init__(self, encoder, neutral):
        self.backward = encoder.backward
        self.obs = encoder.features(neutral)
        self.idle = self.backward.run(['z'],self.obs)[0][0]
        # 1 height + 30*3 relative positions + 31*6 orientations.
        assert self.obs["privileged_state"].shape == (1, 463)
        p = self.obs["privileged_state"][0]
        self.v = p[277:370].reshape(31, 3)
        self.w = p[370:].reshape(31, 3)
        r = p[1:91].reshape(30, 3)
        self.tangent = np.vstack(([0.,0.],np.c_[-r[:,1], r[:,0]]))

    def __call__(self, local_v, omega=0.):
        local_v = vector(local_v, 2)
        if not np.isfinite(omega):
            raise ValueError("nonfinite angular velocity")
        if not omega and not local_v.any():
            return self.idle.copy()
        self.v[:, :2] = local_v + self.tangent * omega
        self.w[:,2] = omega
        # The privileged twist is heading-relative. Gyro is body-relative:
        # projected gravity = R_root.T @ (0,0,-1), so this also covers tilt.
        state = self.obs['state'][0]
        state[61:64] = -.25 * omega * state[58:61]
        return self.backward.run(["z"], self.obs)[0][0]


def limit(v, bound):
    return v * min(1., bound / max(1e-12, np.linalg.norm(v)))


def to_body(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c*v[0] + s*v[1], c*v[1] - s*v[0]])


class Walk:
    """Call update(xy, yaw) with fresh world measurements every 20 ms."""
    def __init__(self, encoder, target):
        self.encoder = encoder
        self.last = None
        self.heading = None
        self.omega = 0.
        self.filtered = np.zeros(2)
        self.cmd = np.zeros(2)
        self.hold = True
        self.pause = 0
        self.set_target(target)

    def set_target(self, target):
        current = vector(target, 2)
        if not np.array_equal(current, getattr(self, "target", None)):
            self.target = current.copy()
            self.pause = 0

    def update(self, xy, yaw):
        """Return an Actor-ready z. This controller owns no actuator or simulator."""
        yaw = float(yaw)
        p = vector(xy, 2)
        if not np.isfinite(yaw):
            raise ValueError("invalid heading")
        if self.heading is None:
            self.heading = yaw
        if self.last is not None:
            self.filtered += .16 * ((p - self.last)*50 - self.filtered)
        self.last = p.copy()
        delta = self.target - p
        dist = np.linalg.norm(delta)
        if self.hold and self.pause <= 0 and dist > .095:
            self.hold = False
        self.pause -= 1
        direction = delta/max(dist, 1e-8)
        speed = self.filtered @ direction
        if not self.hold and dist <= .029 + .215*max(0., speed):
            self.hold = True
            self.pause = 39
        if self.hold:
            goal = np.zeros(2)
        else:
            local = to_body(delta - .16*(self.filtered - speed*direction), yaw)
            u = local / max(1e-8, np.linalg.norm(local))
            # A weak lateral speed can maintain a stationary lean instead of initiating a step.
            demand = min(.80, .54+.56*dist) + .075*max(0., -u[0])
            goal = u * max(demand, .78*abs(u[1]))
        self.cmd += limit(goal - self.cmd, .076)
        err = self.heading-yaw
        desired = np.clip(3*np.arctan2(np.sin(err), np.cos(err)), -.7, .7)
        if self.hold:
            desired=0.
        self.omega += np.clip(desired - self.omega, -.06, .06)
        return self.encoder(self.cmd,self.omega)
