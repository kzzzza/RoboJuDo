"""Position commands in metres for the UFO G1 policy. No PD overrides."""
import mujoco as mj
import numpy as np
from .reference import vector

SIDES=('left','right')


class PalmControl:
    """One per episode. qpos is MuJoCo XYZ + WXYZ + 29 angles."""
    def __init__(self, robot, fixed, sides=('left',), frame='torso', *, kp=.8,ki=2.,lead=.12,kd=.05):
        self.robot=robot
        if isinstance(sides,str): sides=(sides,)
        self.fixed=vector(fixed,36).copy()
        if not np.isclose(np.linalg.norm(self.fixed[3:7]),1.,atol=1e-5):
            raise ValueError('invalid base quaternion')
        self.m=m=robot.model
        self.work=w=mj.MjData(m)
        self.torso=m.body('torso_link').id
        if m.nq!=36 or m.nv!=35 or not np.isclose(m.opt.timestep,.001):
            raise ValueError('controller expects the 29-joint 1 kHz G1 plant')
        if frame not in ('world','torso'): raise ValueError(frame)
        self.frame=frame
        self.sides=tuple(sides)
        if (not 1<=len(sides)<=2 or len(set(sides))!=len(sides)
                or any(s not in SIDES for s in sides)): raise ValueError(sides)
        if not 0<=kp<=1 or not 0<=ki<=6 or not 0<=lead<=.2 or not 0<=kd<=.15: raise ValueError("invalid gains")
        self.body_ids=robot.encoder.body_ids
        self.checked=self.fixed.copy()
        self.ids=np.array([m.site(side+'_palm').id for side in SIDES])
        self.selected=np.array([SIDES.index(s) for s in sides])
        self.lead=lead
        self.kd=kd
        self.joints=np.array([[m.joint(side+'_'+j+'_joint').id for j in (
            'shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
            'wrist_roll','wrist_pitch','wrist_yaw')] for side in SIDES])
        self.qa=m.jnt_qposadr[self.joints]
        self.va=m.jnt_dofadr[self.joints]
        self.lo,self.hi=np.moveaxis(m.jnt_range[self.joints],2,0)
        if (self.fixed[7:]<m.jnt_range[1:,0]).any() or (self.fixed[7:]>m.jnt_range[1:,1]).any():
            raise ValueError('joint limit')
        self.jac=np.zeros((3,m.nv))
        self.kp,self.ki=kp,ki
        w.qpos[:]=self.fixed
        mj.mj_fwdPosition(m,w)
        self.rot=w.xmat[self.torso].reshape(3,3).copy()
        self.origin=w.xpos[self.torso].copy()
        if self.collides(): raise ValueError('initial self-contact')
        self.neutral=self._both(w)
        self.anchor=self.neutral[self.selected].copy()
        self.integral=np.zeros_like(self.neutral)
        self.prev_error=self.integral.copy()
        self.velocity_error=self.integral.copy()
        self.ref=self.fixed.copy()
        self.goal=self.anchor.copy()
        self.z0=self.static(self.fixed)

    def static(self,qpos):
        return self.robot.encoder(qpos)

    def measure(self,data):
        return self._both(data)[self.selected]

    def _both(self, data):
        p=data.site_xpos[self.ids]
        if self.frame=='torso':
            return (p-data.xpos[self.torso])@data.xmat[self.torso].reshape(3,3)
        return p.copy()

    def ik(self,target,q0,iters):
        m,w=self.m,self.work
        w.qpos[:]=q0
        goal=(target@self.rot.T+self.origin) if self.frame=='torso' else target
        for _ in range(iters):
            mj.mj_fwdPosition(m,w)
            e=goal-w.site_xpos[self.ids]
            if np.max(np.abs(e))<.0001: break
            for k,site in enumerate(self.ids):
                mj.mj_jacSite(m,w,self.jac,None,site)
                J=self.jac[:,self.va[k]]
                idx=self.qa[k]
                q=w.qpos[idx]
                rest=.04*(self.fixed[idx]-q)
                step=rest+J.T@np.linalg.solve(J@J.T+.0004*np.eye(3),e[k]-J@rest)
                w.qpos[idx]=np.clip(q+np.clip(step,-.15,.15),self.lo[k]+.01,self.hi[k]-.01)
        mj.mj_fwdPosition(m,w)
        return w.qpos.copy(),np.linalg.norm(goal-w.site_xpos[self.ids],axis=1)

    def preflight(self, goals):
        """Reject a bad 50 Hz path before moving. No integration or actor state change."""
        seq=np.asarray(goals,dtype=float)
        if (seq.ndim!=3 or seq.shape[1:]!=self.anchor.shape or not len(seq)
                or not np.isfinite(seq).all()):
            raise ValueError('expected finite [time,hands,3] position array')
        if np.linalg.norm(np.diff(seq,axis=0,prepend=self.goal[None]),axis=2).max()>.009:
            raise ValueError('reference exceeds 0.45 m/s')
        q=self.checked
        for i,g in enumerate(seq):
            desired=self.neutral.copy()
            desired[self.selected]=g
            q,e=self.ik(desired,q,5)
            if e.max()>.004 or self.collides():
                raise ValueError(f'unreachable or conflicting hand target at {i}, IK error {e} m')
        return seq.copy()

    def move(self, target, seconds=1.6, hold=1.):
        """Return a zero-end-velocity Cartesian path to an absolute target."""
        if not .02<=seconds<=120 or not 0<=hold<=120:
            raise ValueError('invalid move duration')
        target=np.asarray(target,dtype=float)
        if target.shape==(3,) and len(self.sides)==1: target=target[None]
        if target.shape!=self.anchor.shape or not np.isfinite(target).all():
            raise ValueError('expected finite [hands,3] target')
        u=np.linspace(0,1,round(seconds*50)+1)[1:,None,None]
        path=self.goal+(target-self.goal)*(u*u*(3-2*u))
        return self.preflight(np.concatenate([path,np.repeat(target[None],round(hold*50),axis=0)]))

    def command(self, target, data, enabled=True):
        """Produce one z[256] at 50 Hz using current palm feedback and next target."""
        if not enabled:
            return self.z0.copy()
        return self.from_feedback(target,self._both(data))

    def from_feedback(self,target,measured):
        """Sensor API. measured must be [left,right] palm xyz in the command frame."""
        target=np.asarray(target,dtype=float)
        if target.shape==(3,) and len(self.sides)==1: target=target[None]
        if target.shape!=self.anchor.shape or not np.isfinite(target).all():
            raise ValueError('target must be [hands,3]')
        measured=np.asarray(measured,dtype=float)
        if measured.shape!=(2,3) or not np.isfinite(measured).all(): raise ValueError('invalid palm feedback')
        if np.linalg.norm(target-self.goal,axis=1).max()>.009:
            raise ValueError('50 Hz hand reference speed exceeds 0.45 m/s; interpolate first')
        desired=self.neutral.copy()
        desired[self.selected]=target
        previous=self.neutral.copy()
        previous[self.selected]=self.goal
        checked,residual=self.ik(desired,self.checked,5)
        if residual.max()>.004 or self.collides():
            raise ValueError(f'unreachable or conflicting hand target, IK error {residual} m')
        # Express relative arm errors in the anchored FK frame. Keep other palm fixed.
        err=previous-measured
        integral=np.clip(self.integral+self.ki*.02*err,-.08,.08)
        feed=(desired-previous)*(self.lead/.02)
        velocity=.65*self.velocity_error+.35*(err-self.prev_error)*50
        corr=np.clip(self.kp*err+integral+feed+self.kd*velocity,-.09,.09)
        if self.frame=='torso': corr=corr@self.rot.T
        # Damped first-order correction about nominal IK avoids chasing points
        # beyond full extension when compensating policy bias.
        next_ref=self.ref.copy()
        for k,site in enumerate(self.ids):
            mj.mj_jacSite(self.m,self.work,self.jac,None,site)
            J=self.jac[:,self.va[k]]
            delta=J.T@np.linalg.solve(J@J.T+.004*np.eye(3),corr[k])
            q=checked[self.qa[k]]+np.clip(delta,-.35,.35)
            q=np.clip(q,self.lo[k]+.01,self.hi[k]-.01)
            next_ref[self.qa[k]]+=np.clip(q-self.ref[self.qa[k]],-.055,.055)
        self.work.qpos[:]=next_ref
        mj.mj_fwdPosition(self.m,self.work)
        if self.collides(): raise ValueError('collision in corrected reference')
        z=self.static(next_ref)
        if not np.isfinite(z).all() or abs(np.linalg.norm(z)-16)>.001:
            raise ValueError('bad z')
        self.checked=checked
        self.integral=integral
        self.prev_error=err
        self.velocity_error=velocity
        self.ref=next_ref
        self.goal=target.copy()
        return z

    def collides(self):
        g=self.robot.ground
        for c in self.work.contact:
            if c.dist>=0.: continue
            if g not in (c.geom1,c.geom2): return True
            if self.m.geom_bodyid[c.geom2 if c.geom1==g else c.geom1] not in self.robot.feet:
                return True
        return False
