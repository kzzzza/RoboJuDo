"""Paired MuJoCo control using RoboJuDo's stable 1 kHz scene, PD, AHRS, guard and policy."""
from pathlib import Path
from xml.sax.saxutils import escape
import time
import mujoco as mj
import numpy as np
from robojudo.config.g1.env.g1_ufo_sensor_env_cfg import G1SensorMujocoEnvCfg
from robojudo.config.g1.env.g1_ufo_m0_env_cfg import G1UfoM0RealEnvCfg
from robojudo.policy.ufo_task_policy import make_task_policy
from .reference import Reference,vector
from .runtime import TaskLoop,SensorSample,yaw


class Simulator:
    def __init__(self,a):
        self.actor,b=make_task_policy(a.model,a.stable_dir,a.stable_b,a.new_assets,a.yaw)
        self.env=e=G1SensorMujocoEnvCfg(render=False)
        self.real=G1UfoM0RealEnvCfg()
        xml=Path(e.xml)
        meshes=(a.meshes or xml.parent/'meshes').resolve(strict=True)
        m=self.model=mj.MjModel.from_xml_string(xml.read_text().replace(
            'meshdir="meshes"', 'meshdir="'+escape(str(meshes), {'"':'&quot;'})+'"' ))
        m.opt.timestep=e.sim_dt
        names=e.dof.joint_names
        if (m.nq!=36 or m.nu!=29 or e.sim_dt!=.001 or e.sim_decimation!=20 or
            self.real.dof.joint_names!=names or self.actor.cfg_obs_dof.joint_names!=names or
            any(m.joint(j+1).name!=n or m.actuator(j).name!=n for j,n in enumerate(names))):
            raise ValueError('unexpected robot or clock')
        self.encoder=Reference(m,b,self.actor.default_pos)
        self.ground=m.geom('ground').id
        self.feet=[m.body(side+'_ankle_roll_link').id for side in ('left','right')]
        self.toes=[m.site(side+'_foot').id for side in ('left','right')]
        self.caps=np.flatnonzero(np.isin(m.geom_bodyid,self.feet)&(m.geom_type==mj.mjtGeom.mjGEOM_CAPSULE))
        self.kp,self.kd,self.effort=[np.asarray(getattr(e.dof,k)) for k in ('stiffness','damping','torque_limits')]
        self.pelvis=m.body('pelvis').id

    def home(self,args):
        joints=self.actor.default_pos if args.joints is None else vector(args.joints,29)
        xy=vector(args.start,2)
        ang=np.deg2rad(float(args.yaw_deg))
        q=vector(np.r_[xy,.8,np.cos(ang*.5),0.,0.,np.sin(ang*.5),joints],36)
        d=mj.MjData(self.model)
        d.qpos[:]=q
        mj.mj_fwdPosition(self.model,d)
        g=self.caps
        q[2]+=.001-min(d.geom_xpos[g,2]-self.model.geom_size[g,0]-abs(d.geom_xmat[g,8])*self.model.geom_size[g,1])
        return q

    def run(self,a,out):
        start=self.home(a)
        loop=TaskLoop(self,start,a)
        try:
            live=None
            if a.input:
                from .live_session import Interaction, load_inputs
                commands=load_inputs(a) if a.replay_input else None
                n=len(commands) if commands is not None else ticks(a.seconds)
                goals=np.zeros((n,2) if loop.walk else (n,len(a.sides),3))
                live=Interaction(a,loop,commands)
            else:
                goals=targets(loop,a)
            trace={}
            try:
                return episode(self,loop,goals,a,out,trace,live)
            except (Exception,KeyboardInterrupt):
                # The partial file is diagnostic only. It can contain a partially sampled tick.
                saved=goals if live is None else goals[:len(trace.get('qpos',()))]
                np.savez(out/'partial.npz',initial=start,goal=saved,
                         **{key:np.asarray(values) for key,values in trace.items()})
                raise
            finally:
                if live is not None:
                    live.close()
        finally:
            loop.close()


def ticks(t,lo=.02):
    if not np.isfinite(t) or not lo<=t<=300 or abs(t*50-round(t*50))>1e-6:
        raise ValueError('time must be a multiple of .02 s within bounds')
    return round(t*50)


def targets(loop,a):
    if a.task=='walk':
        n=ticks(a.seconds,1.)
        goals=np.tile(vector(a.target,2),(n,1))
        last=0
        for at,x,y in a.switch or []:
            k=ticks(at)
            if k<=last or k>n-50:
                raise ValueError('ordered switch times and one second hold required')
            goals[k:]=vector([x,y],2)
            last=k
        return goals
    hand=loop.hand
    if a.csv:
        csv=np.loadtxt(a.csv,delimiter=',',ndmin=2)
        if csv.shape[1]!=3*len(a.sides) or len(csv)>15000:
            raise ValueError('expected XYZ per selected hand at 50 Hz')
        return hand.preflight(csv.reshape(len(csv),len(a.sides),3))
    ticks(a.seconds)
    ticks(a.hold,0.)
    return hand.move([getattr(a,side) for side in a.sides],a.seconds,a.hold)


def episode(sim,c,goals,a,out,rec,live=None):
    m=sim.model
    d,scratch=mj.MjData(m),mj.MjData(m)
    d.qpos[:]=c.start
    mj.mj_forward(m,d)
    # Virtual support at rest for one second. No simulated root supplied to the estimator.
    zero=np.zeros(3)
    c.calibrate(SensorSample(t,t,c.start[7:].copy(),np.zeros(29),zero,np.array([0.,0.,9.81]))
                for t in np.arange(-199,1)*.005)
    rec.update({k:[] for k in ('qpos','qvel','z','z_actor','action','applied','palm','estimate','velocity',
                          'h_status','h_rotation','time_ms','yaw','foot','sensors','h_valid')})
    feet=d.site_xpos[sim.toes].copy()
    fall=None
    longest=air=nonfoot=collisions=saturation=0
    limits=0.
    lo,hi=m.jnt_range[1:].T
    # Warm ONNX kernels with a zero observation without changing the control history.
    for _ in range(4):
        sim.actor.actor.run(None,{'actor_obs':np.zeros((1,721),np.float32)})
    start=time.perf_counter()
    deadline=start
    if live:
        rec.update(yaw_reference=[],velocity_command=[])
    sensor_ms=[]
    for i,g in enumerate(goals):
        if not live:
            deadline=start+i*.02
        elif i:
            # Never issue a burst of catch-up commands after a scheduler stall.
            deadline=max(deadline+.02,ti+.02)
        if a.clock and deadline>time.perf_counter():
            time.sleep(max(0.,deadline-time.perf_counter()))
        ti=time.perf_counter()
        oracle=None if a.feedback=='h' else (d.qpos[:3].copy(),(scratch if i else d).xmat[sim.pelvis].reshape(3,3).copy())
        if live:
            current=live.step(i,oracle)
            if current is None:
                goals=goals[:i]
                break
            g[:]=current
        z,u=c.command(g,oracle=oracle)
        if live:
            rec['yaw_reference'].append(c.actor.command_yaw)
            rec['velocity_command'].append(np.r_[c.walk.cmd,c.walk.omega] if c.walk else np.zeros(3))
        control=time.perf_counter()-ti
        sensors=0.
        for j in range(20):
            torque=sim.kp*(u-d.qpos[7:])-sim.kd*d.qvel[6:]
            d.ctrl[:]=np.clip(torque,-sim.effort,sim.effort)
            saturation+=int((abs(torque)>sim.effort).any())
            mj.mj_step(m,d)
            if j%5!=4:
                continue
            # Post-integration IMU and joint state must have the same timestamp.
            scratch.time=d.time
            scratch.qpos[:]=d.qpos
            scratch.qvel[:]=d.qvel
            scratch.ctrl[:]=d.ctrl
            mj.mj_forward(m,scratch)
            s=SensorSample(d.time,d.time,d.qpos[7:].copy(),d.qvel[6:].copy(),
                scratch.sensor('imu_ang_vel').data.copy(),scratch.sensor('imu_lin_acc').data.copy())
            ts=time.perf_counter()
            c.feed(s)
            dt=time.perf_counter()-ts
            sensors+=dt
            sensor_ms.append(dt*1000)
            rec['sensors'].append(np.r_[s.timestamp,s.gyro,s.force,s.q,s.dq])
            rec['h_valid'].append(bool(c.info and c.info['valid']))
            contact=False
            for co in scratch.contact:
                if sim.ground in co.geom:
                    body=m.geom_bodyid[co.geom[0] if co.geom[1]==sim.ground else co.geom[1]]
                    if body in sim.feet:
                        contact=True
                    elif co.dist<0.:
                        nonfoot+=1
                elif co.dist<0.:
                    collisions+=1
            air=0 if contact else air+5
            longest=max(air,longest)
        end=time.perf_counter()
        if not np.isfinite(d.qvel).all() or d.warning.number.any() or abs(d.time-(i+1)*.02)>1e-6:
            raise RuntimeError('invalid simulation clock or physics')
        if fall is None and (d.qpos[2]<.36 or scratch.xmat[sim.pelvis,8]<.3):
            fall=i+1
        limits=max(limits,float(max((lo-d.qpos[7:]).max(),(d.qpos[7:]-hi).max())))
        rec['qpos'].append(d.qpos.copy())
        rec['qvel'].append(d.qvel.copy())
        rec['z'].append(z)
        rec['z_actor'].append(c.actor.last_corrected_z.copy())
        rec['action'].append(c.actor.last_raw_action.copy())
        rec['applied'].append(u)
        rec['time_ms'].append(np.array([control,sensors,end-ti,end-(deadline if a.clock else ti)])*1000)
        rec['yaw'].append(yaw(scratch.xmat[sim.pelvis].reshape(3,3)))
        rec['foot'].append(np.linalg.norm(scratch.site_xpos[sim.toes]-feet,axis=1).max())
        if c.hand:
            rec['palm'].append(c.hand.measure(scratch))
        if c.info is not None:
            rec['estimate'].append(c.start[:3]+c.origin@c.info['p'])
            rec['velocity'].append(c.origin@c.info['v'])
            rec['h_rotation'].append(c.origin@c.info['R'])
            rec['h_status'].append([c.info[k] for k in ('valid','status','lost')])
        if live:
            live.show(d.qpos,g)
            if fall is not None or nonfoot or longest>=80:
                live.reason='physics_stop'
                goals=goals[:i+1]
                break
    if not len(goals):
        raise RuntimeError('Window closed before the first control tick')
    rec={k:np.asarray(v) for k,v in rec.items()}
    if rec['qpos'].shape != (len(goals),36):
        raise RuntimeError('truncated trajectory')
    if c.actor.correction_fallback_count:
        raise RuntimeError('degenerate yaw correction')
    np.savez(out/'execution.npz',**rec,goal=goals,initial=c.start,dt=.02)
    q=rec['qpos']
    count=len(q)
    time_ms=rec['time_ms']
    p99=lambda x:float(np.percentile(x,99))
    compute=(time_ms[:,0]+time_ms[:,1])*.001
    timing=p99(time_ms[:,0]+time_ms[:,1])
    ok=fall is None and longest<80 and not nonfoot and not collisions
    row=dict(model=a.model,yaw_step=c.actor.selected_step,actor=c.actor.actor_sha256,
             backward=c.actor.backward_sha256,policy=c.actor.policy_sha256,task=a.task,
             feedback=a.feedback,steps=count,clock=a.clock,fall=fall,air_ms=longest,
             collisions=collisions,nonfoot=nonfoot,foot_cm=100*float(max(rec['foot'])),
             max_limit_rad=limits,saturation=saturation,invalid_control_ticks=c.degraded,
             yaw_peak_deg=float(np.rad2deg(max(abs(np.unwrap(np.r_[np.deg2rad(a.yaw_deg),rec['yaw']])-np.deg2rad(a.yaw_deg))))),
             actor_loop_p99_ms=p99(time_ms[:,0]),sensor_p99_ms=p99(sensor_ms),control_p99_ms=timing,
             simulation_p99_ms=p99(time_ms[:,2]),deadline_p99_ms=p99(time_ms[:,3]) if a.clock else None,
             missed=int(sum(time_ms[:,3]>.020*1000)) if a.clock else None,
             timing_ok=timing<20 and (not a.clock or p99(time_ms[:,3])<20))
    row['control_timing']=dict(configured_hz=50,cycles=count,elapsed_s=end-start,
                               compute_p95_s=float(np.percentile(compute,95)),compute_p99_s=timing*.001,
                               compute_max_s=float(compute.max()),overrun_count=int(sum(compute>.02)),
                               compute_p95_scope='all task cycles, including sensor processing, excluding simulation')
    free_walk=False
    if live:
        row.update(input_mode=a.input,exit_reason=live.reason,brake_ticks=live.stops,
                   input_replay=not live.interactive)
        free_walk=bool(c.walk and not c.walk.pointing)
        if c.walk:
            row['walk_metric']='free' if free_walk else 'waypoint'
            row['displacement_cm']=float(100*np.linalg.norm(q[-1,:2]-c.start[:2]))
        if live.interactive:
            row['wall_hz']=count/(end-start)
            row['timing_ok']=bool(row['timing_ok'] and row['wall_hz']>=49.)
    if c.info is not None:
        delta=rec['estimate'][:,:2]-q[:,:2]
        rms=lambda e:float(np.sqrt(np.mean(np.sum(e**2,axis=-1))))
        row.update(h_xy_rmse_cm=rms(delta)*100,h_end_cm=float(np.linalg.norm(delta[-1])*100),
                   h_vel_rmse=rms(rec['velocity'][:,:2]-rec['qvel'][:,:2]),
                   h_rpe_1s_cm=100*rms(delta[50:]-delta[:-50]) if count>50 else None,
                   invalid_samples=int(sum(~rec['h_valid'])))
    if free_walk:
        # The velocity arrow is for display, not a requested landing point.
        row.update(end_xy=q[-1,:2].tolist())
        ok=ok and limits==0
    elif c.walk:
        final=np.vstack((c.start[:2],q[:,:2]))[-51:]
        err=np.linalg.norm(final-goals[-1],axis=1)
        span=np.linalg.norm(final[:,None]-final[None,:],axis=-1).max()
        ok=ok and err.max()<=.15 and span<=.08 and limits==0
        if live:
            ok=ok and count>=50 and np.all(goals[-50:]==goals[-1])
        cuts=list(1+np.flatnonzero(np.any(goals[1:]!=goals[:-1],axis=1)))+[count]
        if live:
            cuts=[count]
        row['segment_end_cm']=[float(100*np.linalg.norm(q[idx-1,:2]-goals[idx-1])) for idx in cuts]
        row.update(end_cm=float(err[-1]*100),worst_cm=float(err.max()*100),span_cm=float(span*100),
                   end_xy=q[-1,:2].tolist())
    else:
        err=100*np.linalg.norm(rec['palm']-goals,axis=2)
        rms=np.sqrt(np.mean(err**2,axis=0))
        row.update(rms_cm=rms.tolist(),peak_cm=float(err.max()))
        ok=ok and max(rms)<=5 and row['foot_cm']<=3 and limits==0
    row['tracking_ok']=bool(ok)
    row['max_gap_ticks']=c.max_bad
    row['motion_ok']=bool(ok and not c.degraded)
    return row
