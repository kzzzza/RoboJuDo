"""Bounded G1 palm reference editing. No policy, estimate or actuator side effects.

World XYZ in metres and optional WXYZ specify each MuJoCo palm site. World
targets require a valid measured root pose aligned with the reference. A returned
step_xy is a request to the caller, never a change to the supplied root pose.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


SIDES = ('left', 'right')
JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
          'wrist_roll', 'wrist_pitch', 'wrist_yaw')


@dataclass(frozen=True)
class ReachResult:
    qpos: np.ndarray
    status: str
    step_xy: np.ndarray
    position_error_m: dict
    orientation_error_rad: dict


def _pose(value, n):
    q = np.asarray(value, dtype=float)
    if q.shape != (n,) or not np.isfinite(q).all():
        raise ValueError('expected finite pose of length ' + str(n))
    if n >= 7 and abs(np.linalg.norm(q[3:7])-1.) > .0001:
        raise ValueError('expected normalized WXYZ quaternion')
    return q.copy()


def _limit(x, bound):
    return x * min(1., bound / max(np.linalg.norm(x), 1e-12))


def _R(q):
    return Rotation.from_quat(q[[4, 5, 6, 3]]).as_matrix()


def _angle(R):
    return Rotation.from_matrix(R).as_rotvec()


class ReachIK:
    """One instance per calibration. Pass only valid, same-timestamp H and joints.

    Active arms move at most 2.75 rad/s per joint, in the reference, not as a
    motor target. Unselected joints are inherited from the current reference.
    Position-only goals do not impose a wrist attitude. The measured error
    returned belongs to this tick, before applying the next reference.
    """

    def __init__(self, model, start, *, angular_limit=.16):
        self.angular_limit = angular_limit
        self.m = m = model
        if m.nq != 36 or m.nv != 35:
            raise ValueError('expected the G1 29 joint model')
        self.w = mj.MjData(m)
        self.torso = m.body('torso_link').id
        self.ids = np.array([m.site(side+'_palm').id for side in SIDES])
        joints = np.array([[m.joint(side+'_'+name+'_joint').id for name in JOINTS]
                           for side in SIDES])
        self.qa = m.jnt_qposadr[joints]
        self.va = m.jnt_dofadr[joints]
        self.lo, self.hi = np.moveaxis(m.jnt_range[joints], 2, 0)
        self.jac = np.zeros((6, m.nv))
        self.eye = (np.eye(3), np.eye(6))
        self.reset(start)

    def reset(self, start):
        self.last = _pose(start, 36)
        self.nominal = self.last.copy()
        self.active = set()
        self.integral = np.zeros((2, 6))

    def _fk(self, q):
        self.w.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.w)

    def _palms(self, q, frame):
        if frame not in ('world', 'torso'):
            raise ValueError('expected world or torso')
        self._fk(q)
        w = self.w
        p = w.site_xpos[self.ids]
        R = w.site_xmat[self.ids].reshape(2, 3, 3)
        if frame == 'torso':
            T = w.xmat[self.torso].reshape(3, 3)
            p = (p - w.xpos[self.torso]) @ T
            R = T.T @ R
        return p, R

    def measure(self, qpos, frame='world'):
        p, R = self._palms(_pose(qpos, 36), frame)
        quat = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
        return {s: np.concatenate((p[i], quat[i])) for i, s in enumerate(SIDES)}

    def _collision(self, q, active):
        self._fk(q)
        for contact in self.w.contact:
            if contact.dist < 0.:
                if any(body in active for body in self.m.geom_bodyid[contact.geom]):
                    return True
        return False

    def _delta(self, i, p, R):
        site = self.ids[i]
        dp = p - self.w.site_xpos[site]
        dr = None if R is None else _angle(R @ self.w.site_xmat[site].reshape(3, 3).T)
        return dp, dr

    def _increment(self, i, dp, dr, rest):
        # Weight radians by 12 cm per radian. One damped solve per arm.
        J = self.jac
        mj.mj_jacSite(self.m, self.w, J[:3], J[3:] if dr is not None else None, self.ids[i])
        if dr is None:
            A, e = J[:3, self.va[i]], dp
        else:
            A = J[:, self.va[i]]
            A[3:] *= .12
            e = np.concatenate((dp, .12*dr))
        D = A @ A.T + .00045*self.eye[int(dr is not None)]
        return rest + A.T @ np.linalg.solve(D, e-A@rest)

    def _solve(self, q, origin, goals, rounds):
        q = q.copy()
        for k in range(rounds + 1):
            self._fk(q)
            residuals = {i: self._delta(i, *goal) for i, goal in goals.items()}
            if k == rounds:
                break
            done = True
            for i, (dp, dr) in residuals.items():
                if np.linalg.norm(dp) < .001 and (dr is None or np.linalg.norm(dr) < .01):
                    continue
                done = False
                idx = self.qa[i]
                rest = .018*(origin[idx]-q[idx])
                step = self._increment(i, dp, dr, rest)
                q[idx] = np.clip(q[idx]+np.clip(step, -.25, .25), self.lo[i]+.005, self.hi[i]-.005)
            if done:
                break
        return q, residuals

    @staticmethod
    def _ok(distances):
        return all(np.linalg.norm(p) <= .009 and (r is None or np.linalg.norm(r) <= .075)
                   for p, r in distances.values())

    def _propose(self, reference, goals, residuals, active, transform):
        # Verify a common XY displacement for ALL requested hands. Testing a
        # translated world target in the fixed-base model keeps the root intact.
        dp = transform.T @ max((v[0] for v in residuals.values()), key=np.linalg.norm)
        xy = np.linalg.norm(dp[:2])
        if xy < .006 or xy > .30 or abs(dp[2]) > .14:
            return None
        for margin in (.055, .115, .165):
            candidate = dp[:2]/xy * np.clip(xy+margin, .15, .30)
            shift = transform @ np.array([candidate[0], candidate[1], 0.])
            test = {i: (p-shift, R) for i, (p, R) in goals.items()}
            q, residuals = self._solve(reference, reference, test, 10)
            if self._ok(residuals) and not self._collision(q, active):
                return candidate
        return None

    def step(self, reference, measured, targets, frame='world', dt=.02):
        ref = _pose(reference, 36)
        sensed = _pose(measured, 36)
        if not isinstance(targets, dict) or not targets or not set(targets).issubset(SIDES):
            raise ValueError('supply a left and/or right target')
        if not np.isscalar(dt) or not .005 <= dt <= .04:
            raise ValueError('invalid control period')
        actual, rotations = self._palms(sensed, frame)
        # A world request is converted through the current measured torso, then
        # placed on the current reference torso. Legs/waist/root are never edited.
        measured_R = self.w.xmat[self.torso].reshape(3, 3).copy()
        measured_p = self.w.xpos[self.torso].copy()
        self._fk(ref)
        T = self.w.xmat[self.torso].reshape(3, 3).copy()
        p0 = self.w.xpos[self.torso].copy()
        transform = T @ measured_R.T if frame == 'world' else T
        anchor = measured_p if frame == 'world' else np.zeros(3)
        errors, angles, goals, feedback = {}, {}, {}, {}
        seed = ref.copy()
        prev = ref.copy()
        selected = set()
        active = set()
        for side, value in targets.items():
            i = SIDES.index(side)
            n = 3 if np.shape(value) == (3,) else 7
            x = _pose(value, n)
            R = _R(x) if n == 7 else None
            dp = x[:3]-actual[i]
            dr = _angle(R @ rotations[i].T) if R is not None else None
            errors[side] = float(np.linalg.norm(dp))
            if dr is not None:
                angles[side] = float(np.linalg.norm(dr))
            goals[i] = (p0 + transform @ (x[:3]-anchor), None if R is None else transform @ R)
            feedback[i] = (transform @ dp, None if R is None else transform @ dr)
            selected.add(i)
            active.update(self.m.dof_bodyid[self.va[i]])
            idx = self.qa[i]
            prev[idx] = self.last[idx]
            if i in self.active:
                seed[idx] = self.nominal[idx]

        def result(q, status, shift=None):
            return ReachResult(q.copy(), status, np.zeros(2) if shift is None else shift.copy(),
                               errors, angles)

        nominal, residuals = self._solve(seed, ref, goals, 3 if selected==self.active else 9)
        if not self._ok(residuals) and selected == self.active:
            nominal, residuals = self._solve(nominal, ref, goals, 6)
        if not self._ok(residuals):
            if frame == 'world':
                shift = self._propose(ref, goals, residuals, active, transform)
                if shift is not None:
                    return result(ref, 'step_required', shift)
            return result(ref, 'unreachable')
        if self._collision(nominal, active):
            return result(ref, 'collision')
        integral = np.zeros_like(self.integral)
        corrected = nominal.copy()
        for i, (dp, dr) in feedback.items():
            # Integrate only small residuals, never a requested large move.
            if i in self.active:
                integral[i] = self.integral[i]
            if np.linalg.norm(dp) < .09:
                integral[i,:3] = _limit(integral[i,:3]+dt*1.65*dp, .055)
            else:
                integral[i,:3] *= .8
            if dr is not None:
                if np.linalg.norm(dr) < .3:
                    integral[i,3:] = _limit(integral[i,3:]+dt*dr, self.angular_limit)
                else:
                    integral[i,3:] *= .8
            else:
                integral[i,3:] = 0.
            fix = self._increment(i, _limit(.62*dp+integral[i,:3],.065),
                                  None if dr is None else _limit(.45*dr+integral[i,3:],self.angular_limit+.05),
                                  np.zeros(7))
            idx = self.qa[i]
            corrected[idx] = np.clip(nominal[idx]+np.clip(fix,-.30,.30), self.lo[i]+.005, self.hi[i]-.005)
        indices = self.qa[sorted(selected)].ravel()
        for candidate in (corrected, nominal):
            result_q = ref.copy()
            result_q[indices] = prev[indices]+np.clip(candidate[indices]-prev[indices],-2.75*dt,2.75*dt)
            if not self._collision(result_q, active):
                if candidate is nominal:
                    integral *= 0.
                break
        else:
            return result(ref, 'collision')
        self.active, self.nominal = selected, nominal
        self.integral, self.last = integral, result_q.copy()
        reached = max(errors.values()) <= .025 and max(angles.values(), default=0.) <= .12
        return result(result_q, 'reached' if reached else 'tracking')
