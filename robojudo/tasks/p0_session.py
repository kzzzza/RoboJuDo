"""MuJoCo session owner. Physics state is restricted to sensors, logging and fault detection."""
from collections import deque
import json
from time import monotonic, perf_counter

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .runtime import SensorSample, TaskLoop, yaw
from .p0_driver import Driver, tilt
from .p0_protocol import Inbox


class Session:
    def __init__(self, sim, args, bank, log, telemetry, live=True):
        self.sim, self.args, self.bank = sim, args, bank
        self.log, self.telemetry, self.live = log, telemetry, live
        self.inbox = Inbox(bank.names if bank else ())
        self.trail, self.timing = deque(maxlen=300), deque(maxlen=1000)
        self.invalid_samples = 0
        self.steps = self.faults = self.lost = self.self_contacts = 0
        self.p99 = self.control_p99 = 0.
        self.control_times = deque(maxlen=1000)
        self.loop = None
        self.reset()

    def close(self):
        if self.loop is not None:
            self.loop.close()

    def write(self, **row):
        print(json.dumps(row, allow_nan=False), file=self.log, flush=True)

    def event(self, seq, action, phase, detail, t):
        self.inbox.event(seq, action, phase, detail, t)
        self.write(id=seq, action=action, phase=phase, time=t, detail=detail)

    def reset(self):
        self.close()
        self.trail.clear()
        self.times = deque(maxlen=51)
        self.air = 0
        self.frozen = False
        self.valid = False
        self.start_time = monotonic()
        sim = self.sim
        start = sim.home(self.args)
        self.d, self.scratch = mj.MjData(sim.model), mj.MjData(sim.model)
        self.d.qpos[:] = start
        mj.mj_forward(sim.model, self.d)
        self.loop = c = TaskLoop(sim, start, self.args)
        c.walk = self.driver = Driver(c, self.bank, self.event)
        c.calibrate(SensorSample(t, t, start[7:].copy(), np.zeros(29), np.zeros(3), np.array([0., 0., 9.81]))
                    for t in np.arange(-199, 1)*.005)
        self.measure()

    def measure(self):
        self.oracle = None
        if self.args.feedback == 'truth':
            q = self.d.qpos
            self.oracle = (q[:3].copy(), Rotation.from_quat(q[[4, 5, 6, 3]]).as_matrix())
        state = self.oracle if self.oracle is not None else self.loop.estimate()
        self.valid = state is not None
        if self.valid:
            p, rot = state
            self.driver.q = np.r_[p, Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]], self.loop.last_raw.q]
            self.heading = yaw(rot)

    def physics(self, u):
        sim, d, w = self.sim, self.d, self.scratch
        m = sim.model
        feed_s = 0.
        for j in range(20):
            torque = sim.kp*(u-d.qpos[7:])-sim.kd*d.qvel[6:]
            d.ctrl[:] = np.clip(torque, -sim.effort, sim.effort)
            mj.mj_step(m, d)
            if j % 5 != 4:
                continue
            w.time = d.time
            w.qpos[:], w.qvel[:], w.ctrl[:] = d.qpos, d.qvel, d.ctrl
            mj.mj_forward(m, w)
            t = perf_counter()
            self.loop.feed(SensorSample(d.time, d.time, d.qpos[7:].copy(), d.qvel[6:].copy(),
                                        w.sensor('imu_ang_vel').data.copy(), w.sensor('imu_lin_acc').data.copy()))
            feed_s += perf_counter()-t
            if self.loop.h is not None and not self.loop.info['valid']:
                self.invalid_samples += 1
            contact = False
            for co in w.contact:
                if sim.ground in co.geom:
                    body = m.geom_bodyid[co.geom[0] if co.geom[1] == sim.ground else co.geom[1]]
                    if body in sim.feet:
                        contact = True
                    elif co.dist < 0.:
                        raise RuntimeError('non-foot ground contact')
                elif co.dist < 0.:
                    self.self_contacts += 1
            self.air = 0 if contact else self.air+5
            if self.air >= 80 or d.qpos[2] < .36 or w.xmat[sim.pelvis, 8] < .3:
                raise RuntimeError('lost foot support or fell')
        if not np.isfinite(d.qvel).all() or d.warning.number.any() or abs(d.time-self.loop.k*.02) > 1e-6:
            raise RuntimeError('invalid physics or simulation clock')
        return feed_s

    def dispatch(self, item):
        seq, msg, received = item
        self.write(id=seq, command=msg, step=self.steps)
        if msg['action'] == 'reset':
            if self.driver.phase == 'RUNNING':
                self.driver.mark('STOPPED', 'reset')
            self.reset()
        elif msg['action'] == 'estop':
            self.frozen = True
        elif self.frozen:
            return self.event(seq, msg['action'], 'FAILED', 'reset required', self.d.time)
        elif not self.valid and msg['action'] != 'stop':
            return self.event(seq, msg['action'], 'FAILED', 'no support measurement', self.d.time)
        self.start_time = received
        self.driver.begin(seq, msg, self.heading, monotonic()-received if self.live else 0.)

    def tick(self):
        item = self.inbox.take()
        try:
            if item:
                self.dispatch(item)
            if not self.frozen:
                self.advance()
        except Exception as exc:
            self.frozen = True
            self.faults += 1
            self.driver.end('FAULT', str(exc))
            if item and item[0] != self.driver.seq:
                self.event(item[0], item[1]['action'], 'FAULT', str(exc), self.d.time)
            self.close()
            self.publish()
            raise
        self.publish()

    def advance(self):
        start = perf_counter()
        self.times.append(start)
        v = self.driver
        if not self.valid:
            self.lost += 1
            v.base.brake()
            if v.targets is not None:
                raise RuntimeError('lost H support while reaching')
        if self.live:
            v.elapsed = max(v.elapsed, monotonic()-self.start_time)
        _, u = self.loop.command(None, oracle=self.oracle)
        command_s = perf_counter()-start
        contacts_before = self.self_contacts
        feed_s = self.physics(u)
        self.steps += 1
        v.elapsed += .02
        self.measure()
        ms = (perf_counter()-start)*1000
        self.timing.append(ms)
        self.control_times.append(1000*(command_s+feed_s))
        if self.steps % 10 == 1:
            self.p99 = float(np.percentile(self.timing, 99))
            self.control_p99 = float(np.percentile(self.control_times, 99))
        # The true trajectory is a diagnostic only. It never goes into the H controller.
        row = dict(step=self.steps, time=self.d.time, id=v.seq, phase=v.phase, ms=ms, control_ms=(feed_s+command_s)*1000, valid=self.valid,
                   estimated=v.q.tolist() if self.valid else None, truth=self.d.qpos.tolist(),
                   twist=[*v.cmd, v.omega], errors=v.errors, stepped=v.stepped,
                   self_contacts=self.self_contacts-contacts_before,
                   goal=v.goal.tolist() if v.goal is not None else None,
                   palms={k: pose.tolist() for k, pose in (v.targets or {}).items()})
        print(json.dumps(row, allow_nan=False), file=self.telemetry)

    def publish(self):
        v, c = self.driver, self.loop
        q = v.q
        c.fk.qpos[:] = q
        mj.mj_kinematics(self.sim.model, c.fk)
        ids = self.sim.encoder.body_ids[1:]
        bones = np.stack((c.fk.xpos[self.sim.model.body_parentid[ids]], c.fk.xpos[ids]), axis=1)
        if self.valid and self.steps % 5 == 0 and not self.frozen:
            self.trail.append(q[:2].tolist())
        palms = v.ik.measure(q)
        roll, pitch = np.degrees(tilt(q))
        hz = (len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times) >= 2 else 0.
        self.inbox.publish(dict(model=self.args.model, feedback=self.args.feedback,
            valid=bool(self.valid and not self.frozen), phase=v.phase, action=v.action, id=v.seq, detail=v.detail,
            time=round(c.k*.02, 3), hz=0. if self.frozen else round(hz, 1), p99_ms=round(self.p99, 3), control_p99_ms=round(self.control_p99, 3), position=q[:3].tolist(),
            yaw=float(np.degrees(self.heading)), roll=float(roll), pitch=float(pitch),
            home_height=float(c.start[2]), hands={k: p[:3].tolist() for k, p in palms.items()},
            bones=bones.tolist(), trail=list(self.trail), goal=v.goal[:2].tolist() if v.goal is not None else None,
            errors=v.errors, stepped=v.stepped, frozen=self.frozen, steps=self.steps))
