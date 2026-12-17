"""One command at a time, on the existing sensor-only 50 Hz task loop."""
import numpy as np
from scipy.spatial.transform import Rotation

from .p0_base import P0Base
from .p0_reach import ReachIK
from .walk import to_body


def encode(encoder, pose, velocity, omega):
    # Same heading-frame twist as VelocityEncoder, on a moving pose reference.
    obs = encoder.features(pose)
    p = obs['privileged_state'][0]
    v = p[277:370].reshape(31, 3)
    r = p[1:91].reshape(30, 3)
    v[:, :2] = velocity
    v[1:, :2] += np.column_stack((-r[:, 1], r[:, 0])) * omega
    p[370:].reshape(31, 3)[:, 2] = omega
    s = obs['state'][0]
    s[61:64] = -.25 * omega * s[58:61]
    return encoder.backward.run(['z'], obs)[0][0]


def tilt(q):
    root = Rotation.from_quat(q[[4, 5, 6, 3]])
    return (root * Rotation.from_euler('ZXY', q[19:22])).as_euler('xyz')[:2]


class Driver:
    """TaskLoop.walk adapter. Only measured states enter this controller."""

    def __init__(self, loop, bank, event):
        self.loop, self.bank, self.event = loop, bank, event
        self.base = P0Base(loop.start, arm_clearance=True)
        self.ik = ReachIK(loop.robot.model, loop.start, angular_limit=.32 if loop.actor.model_name == '192m' else .16)
        self.seq, self.action, self.phase, self.detail = 0, 'idle', 'IDLE', ''
        self.cmd = np.zeros(2)
        self.omega = self.yaw_offset = 0.
        self.filtered = np.zeros(2)
        self.last = None
        self.posture = np.zeros(3)
        self.q = loop.start.copy()
        self.goal = self.targets = self.fb_z = None
        self.stepping = self.stepped = False
        self.errors = {}
        self.elapsed = 0.
        self.duration = 0.
        self.args = {}
        self.streak = 0

    def set_target(self, goal):
        # A target may only be changed by a validated command at a tick boundary.
        if goal is not None:
            raise ValueError('unexpected second target source')

    def mark(self, phase, detail):
        self.phase, self.detail = phase, detail
        self.event(self.seq, self.action, phase, detail, self.loop.k*.02)

    def brake(self):
        self.goal = self.targets = self.fb_z = None
        self.stepping = False
        self.posture.fill(0.)

    def end(self, phase, detail):
        self.brake()
        self.mark(phase, detail)

    def begin(self, seq, msg, heading, lag):
        if self.phase == 'RUNNING':
            self.mark('STOPPED', 'replaced by command %d' % seq)
        self.seq, self.args, self.action = seq, msg, msg['action']
        self.errors = {}
        self.goal = self.targets = self.fb_z = None
        self.stepping = self.stepped = False
        self.streak = self.elapsed = 0
        self.duration = msg.get('duration', 0.)
        self.elapsed = lag
        a = self.action
        if a == 'estop':
            return self.end('STOPPED', 'simulation frozen until reset')
        if a == 'reset':
            return self.end('IDLE', 'simulation recalibrated')
        if a == 'stop':
            self.brake()
        elif lag > .5 or ('duration' in msg and self.duration <= lag):
            return self.end('TIMED_OUT', 'expired before dispatch')
        elif a == 'step':
            dxy = to_body(np.array([msg['dx'], msg['dy']]), -heading)
            self.goal = np.r_[self.q[:2]+dxy, heading+np.deg2rad(msg['dyaw'])]
        elif a == 'goto':
            self.goal = np.array([msg['x'], msg['y'], np.deg2rad(msg['yaw']) if 'yaw' in msg else heading])
        elif a == 'posture':
            self.posture = np.r_[msg['height'], np.deg2rad([msg['roll'], msg['pitch']])]
        elif a == 'reach':
            self.ik.reset(self.q)
            poses = self.ik.measure(self.q, msg['frame'])
            dr = Rotation.from_euler('xyz', [msg['roll'], msg['pitch'], msg['yaw']], degrees=True)
            self.targets = {}
            for side, pose in poses.items():
                if msg['side'] in (side, 'both'):
                    xyz = pose[:3]+[msg['dx'], msg['dy'], msg['dz']]
                    rot = dr * Rotation.from_quat(pose[[4, 5, 6, 3]])
                    self.targets[side] = np.r_[xyz, rot.as_quat()[[3, 0, 1, 2]]]
        elif a == 'fb':
            self.posture.fill(0.)
            self.fb_z = self.bank.command(msg['name'], msg['method'], self.loop.encoder.idle, msg['weight'])
        if self.goal is not None:
            distance = float(np.linalg.norm(self.goal[:2]-self.q[:2]))
            self.tolerance = min(.04, .4*distance) if distance > 0. else .04
        if self.goal is not None and np.linalg.norm(self.goal[:2]) > 3.:
            return self.end('UNREACHABLE', 'outside 3 m workspace')
        self.mark('RUNNING', 'accepted')

    def _hand(self, out, heading):
        if self.stepping:
            if not out.settled:
                return out.qpos
            self.stepping = False
            self.ik.reset(self.q)
            self.mark('RUNNING', 'step settled, resuming original world target')
        r = self.ik.step(out.qpos, self.q, self.targets, self.args['frame'])
        self.errors = dict(hand_m=r.position_error_m, rotation_rad=r.orientation_error_rad)
        if r.status in ('tracking', 'reached'):
            self.streak = self.streak+1 if r.status == 'reached' else 0
            if self.phase == 'RUNNING' and self.streak >= 10 and out.settled:
                self.mark('SUCCEEDED', 'hand pose held')
            return r.qpos
        if (r.status == 'step_required' and self.phase == 'RUNNING' and self.args['auto_step']
                and not self.stepped and np.linalg.norm(r.step_xy) <= .30
                and np.linalg.norm(self.q[:2]+r.step_xy) <= 3.):
            self.goal = np.r_[self.q[:2]+r.step_xy, heading]
            self.stepping = self.stepped = True
            self.streak = 0
            self.mark('RUNNING', 'one bounded corrective step')
        else:
            self.end('UNREACHABLE', r.status)
        return out.qpos

    def update(self, xy, yaw):
        a, m = self.action, self.args
        moving = self.phase == 'RUNNING'
        if moving and self.elapsed >= (12. if a in ('goto', 'reach') else 6.):
            self.end('TIMED_OUT', 'did not settle in time')
            moving = False
        active = moving and self.elapsed < self.duration-1e-8
        v = [m['vx'], m['vy'], np.deg2rad(m['yaw_rate'])] if active and a == 'walk' else None
        out = self.base.update(self.q, velocity=v, target=self.goal, torso=self.posture,
                               reference=self.loop.start if self.targets is not None else None)
        self.cmd, self.omega, self.yaw_offset = out.local_v.copy(), out.omega, out.yaw_offset
        pose = out.qpos
        if self.targets is not None:
            pose = self._hand(out, yaw)
        elif moving:
            if a in ('goto', 'step'):
                self.errors = dict(xy_m=float(np.linalg.norm(self.goal[:2]-xy)),
                                   yaw_deg=float(np.degrees(abs(np.angle(np.exp(1j*(self.goal[2]-yaw)))))))
                self.streak = self.streak+1 if self.errors['xy_m'] < self.tolerance else 0
                if out.settled and self.streak >= 10 and self.base.micro is None:
                    self.mark('SUCCEEDED', 'position and heading settled')
            elif a == 'posture':
                error = self.posture - np.r_[self.q[2]-self.loop.start[2], tilt(self.q)]
                self.errors = dict(height_m=float(error[0]), tilt_deg=np.degrees(error[1:]).tolist())
                ok = abs(error[0]) < .025 and max(abs(error[1:])) < .0524
                self.streak = self.streak+1 if ok else 0
                if self.streak >= 25 and out.settled and self.elapsed >= 1.4:
                    self.mark('SUCCEEDED', 'posture held')
            elif not active and out.settled:
                self.streak += 1
                if self.streak >= 10:
                    self.mark('STOPPED' if a == 'stop' else 'SUCCEEDED', 'braked')
            else:
                self.streak = 0
        if active and a == 'fb':
            return self.fb_z.copy()
        return encode(self.loop.robot.encoder, pose, self.cmd, self.omega)
