"""Stationary 64+463 B inputs. FK runs exclusively on the reference model."""
import numpy as np
import mujoco as mj

BODIES = ('pelvis', 'left_hip_pitch_link', 'left_hip_roll_link', 'left_hip_yaw_link', 'left_knee_link', 'left_ankle_pitch_link', 'left_ankle_roll_link', 'right_hip_pitch_link', 'right_hip_roll_link', 'right_hip_yaw_link', 'right_knee_link', 'right_ankle_pitch_link', 'right_ankle_roll_link', 'waist_yaw_link', 'waist_roll_link', 'torso_link', 'left_shoulder_pitch_link', 'left_shoulder_roll_link', 'left_shoulder_yaw_link', 'left_elbow_link', 'left_wrist_roll_link', 'left_wrist_pitch_link', 'left_wrist_yaw_link', 'right_shoulder_pitch_link', 'right_shoulder_roll_link', 'right_shoulder_yaw_link', 'right_elbow_link', 'right_wrist_roll_link', 'right_wrist_pitch_link', 'right_wrist_yaw_link')


def vector(value,n):
    x=np.asarray(value,dtype=float)
    if x.shape!=(n,) or not np.isfinite(x).all():
        raise ValueError(f'expected a finite vector of length {n}')
    return x


class Reference:
    def __init__(self,model,backward,default):
        self.m=model
        self.work=mj.MjData(model)
        self.default=vector(default,29)
        self.body_ids=np.array([model.body(n).id for n in BODIES])
        self.torso=model.body('torso_link').id
        self.backward=backward

    def __call__(self,qpos):
        return self.backward.run(['z'],self.features(qpos))[0][0]

    def features(self,qpos):
        qpos=vector(qpos,36)
        if abs(np.linalg.norm(qpos[3:7])-1)>.0001:
            raise ValueError('expected unit quaternion')
        w=self.work
        w.qpos[:]=qpos
        mj.mj_kinematics(self.m,w)
        xyz=w.xpos[self.body_ids]
        rot=w.xmat[self.body_ids].reshape(-1,3,3)
        R=w.xmat[self.torso].reshape(3,3)
        f=rot[0,:2,0]
        if np.linalg.norm(f)<1e-6: raise ValueError('base heading undefined')
        c,s=f/np.linalg.norm(f)
        heading=np.array([[c,s,0],[-s,c,0],[0.,0.,1.]])
        state=np.zeros((1,64),np.float32)
        state[0,:29]=qpos[7:]-self.default
        state[0,58:61]=-rot[0,2]
        priv=np.zeros((1,463),np.float32)
        priv[0,0]=xyz[0,2]
        priv[0,1:88]=((xyz[1:]-xyz[0])@heading.T).ravel()
        priv[0,88:91]=heading@(w.xpos[self.torso]+.35*R[:,2]-xyz[0])
        o=priv[0,91:277].reshape(31,6)
        o[:-1,:3]=rot[:,:,0]@heading.T
        o[:-1,3:]=rot[:,:,2]@heading.T
        o[-1,:3]=heading@R[:,0]
        o[-1,3:]=heading@R[:,2]
        return {'state':state,'privileged_state':priv}
