"""Bounded G1 pose references for a 50 Hz UFO task loop, never joint actions."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .reference import vector
from .walk import limit, to_body


def _wrap(delta):
    return float(np.arctan2(np.sin(delta), np.cos(delta)))


def _root(q):
    if abs(np.linalg.norm(q[3:7])-1.) > 1e-4:
        raise ValueError("invalid base quaternion")
    return Rotation.from_quat(q[[4, 5, 6, 3]])


def _heading(rot):
    f = rot.as_matrix()[:2, 0]
    if np.linalg.norm(f) < 1e-5:
        raise ValueError("undefined heading")
    return float(np.arctan2(f[1], f[0]))


@dataclass(frozen=True)
class BaseOutput:
    qpos: np.ndarray
    local_v: np.ndarray
    omega: float
    yaw_offset: float
    settled: bool


class P0Base:
    """One controller per calibration. Measured qpos is H root + encoder joints.

    target is world [x, y, yaw], velocity is body [forward, left, yaw rate].
    torso is [pelvis height change from startup, torso roll, torso pitch].
    SI units throughout. Pass neither navigation request to brake and hold yaw.
    """

    def __init__(self, start_qpos, *, arm_clearance=False):
        self.arm_clearance = bool(arm_clearance)
        self.start = vector(start_qpos, 36).copy()
        self.origin = _heading(_root(self.start))
        self.reset()

    def reset(self):
        self.last = None
        self.speed = np.zeros(2)
        self.cmd = np.zeros(2)
        self.omega = 0.
        self.goal = None
        self.mode = None
        self.heading = self.origin
        self.hold = False
        self.integral = np.zeros(2)
        self.bias = 0.
        self.pose = np.zeros(3)
        self.knee = 0.
        self.micro = None
        self.swing_delta = np.zeros(12)
        self.arm_ticks = 0
        self.arm_open = 0.
        self.last_q = self.start.copy()
        self.good = 0

    def _output(self, q):
        self.last_q = q.copy()
        return BaseOutput(q.copy(), self.cmd.copy(), self.omega, self.heading-self.origin+self.bias, self.good >= 15)

    def brake(self):
        """No new feedback on a missed support tick. Caller enforces fault timeout."""
        self.last = None
        self.speed.fill(0.)
        self.cmd *= .55
        self.omega *= .55
        self.good = 0
        return self._output(self.last_q)

    def _posture(self, measured, root, torso, q):
        goal = np.zeros(3) if torso is None else vector(torso, 3)
        if not -.12 <= goal[0] <= 0. or abs(goal[1]) > np.deg2rad(8.) or abs(goal[2]) > np.deg2rad(12.):
            raise ValueError("torso request outside height/roll/pitch limits")
        desired = goal.copy()
        desired[0] *= .68
        if torso is not None and goal.any():
            actual = (root * Rotation.from_euler("ZXY", measured[19:22])).as_euler("xyz")[:2]
            error = goal - np.r_[measured[2]-self.start[2], actual]
            desired += np.clip(error * [.38, .65, .65], [-.018, -.07, -.08], [.018, .07, .08])
            desired[0] = np.clip(desired[0], -.135, 0.)
        rate = np.array([.003, .012, .012])
        self.pose += np.clip(desired-self.pose, -rate, rate)
        # Symmetric two-link squat based on the nominal G1 knee angle (0.30 rad).
        # Split flexion at hip and ankle, keeping the soles parallel to the floor.
        knee = 2.*np.arccos(np.cos(.15)+self.pose[0]/.60)-.30 if self.pose[0] else 0.
        self.knee += float(np.clip(knee-self.knee, -.034, .034))
        q[2] += .60*(np.cos(.15+.5*self.knee)-np.cos(.15))
        for j in (7, 13):
            q[j] -= .5*self.knee
            q[j+3] += self.knee
            q[j+4] -= .5*self.knee
        q[20:22] += self.pose[1:]

    def _swing(self, q):
        # Alternate two short swings only for a discrete 7.5–11.5 cm goal.
        # Smaller targets use feedback alone, avoiding oversized planted steps.
        direction, i = self.micro
        t = i*.02
        self.micro = (direction, i+1) if i < 78 else None
        first = -1 if direction[1] < -.018 else 1
        def smooth(x):
            x = np.clip(x, 0., 1.)
            return x*x*(3.-2.*x)
        shift = -.045*first*np.sin(min(t, 1.54)*np.pi/.77)
        center = smooth((t-.20)/1.13)
        for sign, j in ((1, 7), (-1, 13)):
            u = np.clip((t-(.16 if sign==first else .93))/.46, 0., 1.)
            dx, dy = direction*(smooth(u)-center)
            dy -= shift
            lift = .026*np.sin(u*np.pi)**2
            knee = 2*np.arccos(np.cos(.15)-lift/.60)-.30
            q[j] += -.5*knee - dx/.60
            q[j+1] += dy/.60
            q[j+3] += knee
            q[j+4] += -.5*knee + dx/.60
            q[j+5] -= dy/.60

    def update(self, measured_qpos, velocity=None, target=None, torso=None, reference=None):
        q = self.start.copy() if reference is None else vector(reference, 36).copy()
        _root(q)
        measured = vector(measured_qpos, 36)
        root = _root(measured)
        yaw = _heading(root)
        if velocity is not None and target is not None:
            raise ValueError("choose body velocity or a world target")
        v = vector(velocity, 3) if velocity is not None else np.zeros(3)
        t = vector(target, 3) if target is not None else None
        self._posture(measured, root, torso, q)
        xy = measured[:2]
        if self.last is not None:
            self.speed += .16 * (50.*(xy-self.last)-self.speed)
        self.last = xy.copy()
        mode = "point" if t is not None else ("velocity" if v.any() else "stop")
        if self.mode != mode or (t is not None and not np.array_equal(t, self.goal)):
            self.hold = False
            self.good = 0
            self.goal = None if t is None else t.copy()
            self.integral[:] = 0.
            self.micro = None
            if t is not None:
                dist = np.linalg.norm(t[:2]-xy)
                self.hold = dist <= .115
                if .075 < dist <= .115 and abs(_wrap(t[2]-yaw)) < .1 and (torso is None or not np.any(torso)):
                    self.micro = (to_body(t[:2]-xy, yaw), 0)
            if mode == "stop":
                self.heading += _wrap(yaw-self.heading)
            self.mode = mode
        at = False
        desired = np.zeros(2)
        rate = 0.
        if t is not None:
            delta = t[:2]-xy
            dist = np.linalg.norm(delta)
            direction = delta/max(dist, 1e-8)
            speed = self.speed @ direction
            if self.hold and dist > .14:
                self.hold = False
                self.integral[:] = 0.
            if not self.hold and dist < .027 + .19*max(0., speed):
                self.hold = True
            if self.hold:
                self.integral = limit(self.integral + .02 * (3.5*delta - .32*self.speed), .38)
                desired = limit(to_body(7.2*delta - .62*self.speed + self.integral, yaw), .75)
            else:
                local = to_body(delta-.13*(self.speed-speed*direction), yaw)
                u = local / max(1e-8, np.linalg.norm(local))
                demand = min(.8, .49+.60*dist) + .07*max(0., -u[0])
                desired = u * max(demand, .74*abs(u[1]))
            rate = np.clip(3.*_wrap(t[2]-self.heading), -.8, .8)
            at = dist < .04 and abs(_wrap(t[2]-yaw)) < .07
        elif mode == "velocity":
            rate = np.clip(v[2], -1., 1.)
            measured_v = to_body(self.speed, yaw)
            self.integral = limit(self.integral + .015*(v[:2]-measured_v), .20)
            boost = np.where(v[:2] >= 0., [.105, .215], [.165, .285])*np.tanh(10.*v[:2])
            desired = limit(v[:2]+boost+.35*(v[:2]-measured_v)+self.integral, .85)
        else:
            at = True
        # Slew out of a pending swing on a cancellation or replacement target.
        lift = np.zeros(19)
        if self.micro is not None:
            self._swing(lift)
        self.swing_delta += np.clip(lift[7:19]-self.swing_delta, -.060, .060)
        q[7:19] += self.swing_delta
        # The neutral arms can brush the torso during turning or forward pitch.
        # Leave explicit references (including any hand task) completely alone.
        if self.arm_clearance and reference is None:
            self.arm_ticks = 28 if (abs(rate) > .25 or self.pose[2] > .05) else max(0, self.arm_ticks-1)
            desired_open = .056 if self.arm_ticks else 0.
            self.arm_open += float(np.clip(desired_open-self.arm_open, -.006, .006))
            q[23] += self.arm_open
            q[30] -= self.arm_open
        else:
            self.arm_ticks = 0
            self.arm_open = 0.
        self.heading += .02*rate
        err = _wrap(self.heading-yaw)
        self.heading += np.clip(err, -.42, .42)-err
        if abs(err) < .14:
            self.bias = float(np.clip(self.bias + .02*err, -.12, .12))
        rate = np.clip(rate+3.*_wrap(self.heading-yaw), -1.1, 1.1)
        self.omega += float(np.clip(rate-self.omega, -.06, .06))
        self.cmd += limit(desired-self.cmd, .076)
        self.good = self.good+1 if (at and self.micro is None and np.linalg.norm(self.speed) < .065 and
                                    abs(self.omega) < .12) else 0
        return self._output(q)
