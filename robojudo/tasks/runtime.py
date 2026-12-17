"""Sensor-only UFO task interface. No DDS publisher or hardware driver."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from robojudo.estimation.g1_h import G1H
from robojudo.estimation.ahrs_sensor import SensorEngine, SensorSample
from robojudo.environment.utils.real_target_guard import RealTargetGuard
from robojudo.config.g1.env.g1_ufo_m0_env_cfg import G1UfoM0RealEnvCfg
from .walk import VelocityEncoder, Walk
from .palm import PalmControl
from .reference import vector


def yaw(R):
    return float(np.arctan2(R[1,0],R[0,0]))


class TaskLoop:
    """One session, one task. Request references at 50 Hz with four preceding 200 Hz samples."""

    def __init__(self, robot, start, args):
        self.robot=robot
        self.start=start.copy()
        self.direction=Rotation.from_quat(start[[4,5,6,3]]).as_matrix()
        if args.feedback not in ('truth','h','shadow'):
            raise ValueError('unknown position source')
        self.feedback=args.feedback
        self.fk=mj.MjData(robot.model)
        self.actor=robot.actor
        self.actor.reset()
        self.engine=SensorEngine()
        self.engine.calibrate()
        self.guard=RealTargetGuard(robot.env.dof.position_limits, robot.real.target_velocity_limits,
                                   .02, robot.real.target_slew_safety_factor)
        self.h=None
        self.release=args.h_release
        self.task=args.task
        self.k=0
        self.bad=0
        self.first=None
        self.info=None
        self.last_raw=None
        self.degraded=0
        self.max_bad=0
        self.failed=False
        self.encoder=VelocityEncoder(robot.encoder,start)
        self.walk=self.hand=None
        if args.task=='walk':
            self.walk=Walk(self.encoder,args.target)
        else:
            self.hand=PalmControl(robot,start,args.sides,args.frame)

    def calibrate(self, samples):
        """Use a measured stationary segment. The final sample defines time zero."""
        if self.first is not None:
            raise RuntimeError('recreate the loop after calibration')
        samples=list(samples)
        for s in samples:
            self.sensor=self.engine.step(s)
        if not self.engine.ready:
            raise ValueError('stationary calibration failed')
        if len(samples)<200 or not self.sensor['ready']:
            raise ValueError('incomplete calibration interval')
        self.first=s.timestamp
        self.last_raw=s
        self.origin=self.direction @ self.sensor['R'].T
        self.actor.anchor(self.sensor,self.packet(self.encoder.idle))
        if self.feedback!='truth':
            self.h=G1H(self.release,self.robot.env.dof.joint_names,self.sensor['R'])
            # Initialize using the stationary tail, before accepting any command.
            for packet in samples[-40:]:
                self.info=self.h.step(packet.timestamp-self.first+.195,packet.q,packet.dq,packet.gyro,packet.force)
            if not self.info['valid']:
                self.close()
                raise RuntimeError('no valid support during H calibration')

    def feed(self,s):
        """A regular support update may restore usability before the next control tick.
        Sensor faults and command faults remain latched across support updates.
        """
        if self.failed or self.first is None:
            raise RuntimeError('feed requires a calibrated, active session')
        try:
            self.sensor=self.engine.step(s)
            if self.h is not None:
                self.info=self.h.step(s.timestamp-self.first+.195,s.q,s.dq,s.gyro,s.force)
            self.last_raw=s
        except Exception:
            self.close()
            raise

    def packet(self,z):
        half=.5*getattr(self.walk,'yaw_offset',0.)
        quat=[np.cos(half),0.,0.,np.sin(half)] if half else [1.,0.,0.,0.]
        return dict(z=z,session_id=1,frame_id=self.k,sample_time=self.k*.02,
                    root_quaternion=quat,valid=True,age=0.)

    def estimate(self):
        if not self.info or not self.info['valid']:
            return None
        return self.start[:3]+self.origin@self.info['p'],self.origin@self.info['R']

    def command(self,goal,*,oracle=None):
        """Only the explicit truth and shadow arms may pass an oracle."""
        try:
            return self._command(goal,oracle)
        except Exception:
            self.close()
            raise

    def _command(self,goal,oracle):
        if self.failed or self.first is None or abs(self.last_raw.timestamp-self.first-self.k*.02)>1e-5:
            self.failed=True
            raise RuntimeError('incomplete control tick')
        if (self.feedback=='h') != (oracle is None):
            self.failed=True
            raise ValueError('invalid feedback source')
        state=self.estimate() if oracle is None else oracle
        if state is None:
            self.bad+=1
            self.max_bad=max(self.max_bad,self.bad)
            self.degraded+=1
            if self.hand is not None:
                raise RuntimeError('H support lost during a palm trajectory; recalibrate')
            if self.bad>5:
                self.failed=True
                raise RuntimeError('H support lost for more than five ticks; reset required')
            # No task feedback or progression on lost support.
            z=self.encoder.idle.copy()
            if self.walk is not None:
                self.walk.last=None
                self.walk.cmd *= .55
                self.walk.omega *= .55
                z=self.encoder(self.walk.cmd,self.walk.omega)
                self.walk.filtered[:]=0.
        else:
            self.bad=0
            p,R=state
            if self.walk is not None:
                self.walk.set_target(goal)
                z=self.walk.update(p[:2],yaw(R))
            else:
                self.fk.qpos[:]=np.r_[p,Rotation.from_matrix(R).as_quat()[[3,0,1,2]],self.last_raw.q]
                mj.mj_fwdPosition(self.robot.model,self.fk)
                z=self.hand.command(goal,self.fk)
        self.actor.update_sensor(self.sensor)
        obs,_=self.actor.get_observation(None,{'LatentCtrl':self.packet(z)})
        target=self.actor.default_pos+self.actor.get_action(obs)
        applied=self.guard.filter(target,self.last_raw.q)
        self.actor.record_applied(applied)
        self.k+=1
        return z,applied

    def close(self):
        self.failed=True
        if self.h is not None:
            self.h.close()
