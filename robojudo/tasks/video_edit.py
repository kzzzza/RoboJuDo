"""50 Hz reference editing for one frozen UFO. No simulation or actuator access."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from robojudo.policy.ufo_task_policy import _session
from robojudo.video.c_full4_assets import BACKWARD_SHA
from robojudo.video.model_assets import ROOT
from .reference import Reference, vector
from .walk import VelocityEncoder, limit, to_body


DT = .02
XML = ROOT / "assets/robots/g1/g1_ufo_m0.xml"
BACKWARD = ROOT / ".local/rgb_bfm/original_pipeline/models/ufo_g1/backward_encoder.onnx"
SIDES = ("left", "right")


def _robot(xml, names):
    # Reference FK needs the collision shapes and sites, but no display meshes.
    root = ET.parse(xml).getroot()
    for body in root.iter("body"):
        for geom in body.findall("geom[@class='visual']"):
            body.remove(geom)
    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            asset.remove(mesh)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if ((m.nq, m.nv, m.nu) != (36, 35, 29) or len(names) != 29 or
            any(m.joint(i+1).name != name or m.actuator(i).name != name or
                m.jnt_qposadr[i+1] != i+7 or m.jnt_dofadr[i+1] != i+6
                for i, name in enumerate(names))):
        raise ValueError("expected G1 UFO XML joint order")
    return m


def _neutral(m, w, default):
    q = np.r_[0., 0., .8, 1., 0., 0., 0., default]
    w.qpos[:] = q
    mj.mj_fwdPosition(m, w)
    feet = [m.body(side + "_ankle_roll_link").id for side in SIDES]
    g = np.flatnonzero(np.isin(m.geom_bodyid, feet) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE))
    q[2] += .001 - min(w.geom_xpos[g, 2] - m.geom_size[g, 0] -
                       abs(w.geom_xmat[g, 8]) * m.geom_size[g, 1])
    return q


def _heading(q):
    w, x, y, z = q[3:7]
    f = np.array([1. - 2.*(y*y+z*z), 2.*(x*y+w*z)])
    if abs(np.linalg.norm(q[3:7])-1.) > .0001 or np.linalg.norm(f) < 1e-6:
        raise ValueError("invalid video root rotation")
    return np.arctan2(f[1], f[0])


def _z(value):
    z = np.asarray(value, dtype=np.float32)
    if z.shape != (256,) or not np.isclose(np.linalg.norm(z), 16., atol=.001):
        raise ValueError("invalid UFO z")
    return z


class VideoEditor:
    """Use reset() on new sessions, loss of control or changes of z source."""

    def __init__(self, default_pos, joint_names, *, backward_path=None, video_backward=None, xml=None):
        self.m = m = _robot(Path(xml or XML), joint_names)
        self.w = mj.MjData(m)
        self.reencode = video_backward is not None
        if self.reencode and backward_path is not None:
            raise ValueError("Cannot combine a paired B session with a stable backward path")
        b = video_backward if self.reencode else _session(
            Path(backward_path or BACKWARD).expanduser(), BACKWARD_SHA,
            {"state": 64, "privileged_state": 463}, {"z": 256}, False
        )
        self.ref = Reference(m, b, default_pos)
        if not np.array_equal(m.jnt_bodyid[1:], self.ref.body_ids[1:]):
            raise ValueError("G1 body and B feature order disagree")
        self.encoder = VelocityEncoder(self.ref, _neutral(m, self.w, self.ref.default))
        _z(self.encoder.idle)
        self.sites = [m.site(side + "_palm").id for side in SIDES]
        self.toes = [m.site(side + "_foot").id for side in SIDES]
        self.jac = np.empty((3, m.nv))
        # XML has seven joints per arm after legs and waist.
        self.arm_ids = self.ref.body_ids[16:30]
        self.lo, self.hi = m.jnt_range[16:30].T
        self.reset()

    def reset(self):
        self.start_yaw = None
        self.turn = self.omega = self.yaw_offset = 0.
        self.base = self.origin = None
        self.theta = 0.
        self.stale = 0
        self.cmd = np.zeros(2)
        self.prev = np.zeros(2)
        self.offset = np.zeros(2)
        self.error = np.zeros(2)
        self.support = np.zeros(2)
        self.palms = np.zeros((2, 3))
        self.ik_error = np.zeros(2)
        self.backoff = False
        self.dq = np.zeros(14)
        self.last_xyz = np.zeros((14, 3))
        self.last_rot = np.tile(np.eye(3), (14, 1, 1))
        self.last_vel = np.zeros((14, 3))
        self.last_omega = np.zeros((14, 3))

    def metrics(self):
        """XY offset/error in video world axes, command in reference heading axes."""
        return dict(velocity=self.cmd.tolist(), omega=float(self.omega),
                    yaw_offset=float(self.yaw_offset), xy_offset=self.offset.tolist(),
                    xy_error=self.error.tolist(), h_missing_ticks=self.stale,
                    support=self.support.tolist(), palms=self.palms.tolist(),
                    ik_error=self.ik_error.tolist(), ik_backoff=self.backoff)

    def walk(self, velocity, yaw_rate=0., yaw=0.):
        """Body forward/left m/s and rad/s -> (z, cumulative relative yaw in radians)."""
        # A small direct B velocity can produce a stationary lean. Map the
        # bounded joystick range to the existing manual walk envelope instead.
        # Matched simulations showed a stronger response on the left than right.
        stick = limit(vector(velocity, 2) / [.55, .35], 1.)
        gain = 1.9 - .9*np.linalg.norm(stick)
        speed = stick * gain * [.78, .60 if stick[1] > 0. else .78]
        if not np.isfinite([yaw_rate, yaw]).all():
            raise ValueError("invalid walk yaw")
        if self.start_yaw is None:
            self.start_yaw = float(yaw)
        self.turn += np.clip(np.clip(yaw_rate, -.5, .5)-self.turn, -.06, .06)
        self.yaw_offset += self.turn * DT
        error = self.start_yaw + self.yaw_offset - yaw
        error = np.arctan2(np.sin(error), np.cos(error))
        clipped = np.clip(error, -.42, .42)
        self.yaw_offset += clipped-error
        self.omega += np.clip(np.clip(self.turn+2.*clipped, -1.1, 1.1)-self.omega, -.06, .06)
        self.cmd += limit(speed-self.cmd, .076)
        return _z(self.encoder(self.cmd, self.omega)), float(self.yaw_offset)

    def _translation(self, q, h, velocity, xy, yaw, feedback):
        # The velocity is *extra* motion on top of teacher velocities. With H
        # available, integrate only this extra part and retain it on release.
        v = limit(velocity, .32)
        if not feedback:
            if self.base is not None:
                self.prev = to_body(self.prev, h)
            self.base = None
            self.stale = 0
            self.error.fill(0.)
            self.offset.fill(0.)
            self.prev += limit(v-self.prev, .025)
            return self.prev.copy()
        if xy is None or yaw is None:
            self.stale += 1
            self.prev *= .55
            if self.stale > 5:
                raise ValueError("lost position feedback, reset video editor")
        else:
            xy = vector(xy, 2)
            if not np.isfinite(yaw):
                raise ValueError("invalid position yaw")
            self.stale = 0
            if self.base is None:
                self.origin, self.base = q[:2].copy(), xy.copy()
                self.theta = h-yaw
                self.prev.fill(0.)
            measured = to_body(xy-self.base, -self.theta)
            manual = to_body(v, -self.theta-yaw)
            # Keep the accumulated target bounded if tracking is obstructed.
            proposed = limit(self.offset + DT*manual, 1.)
            rate = (proposed-self.offset)/DT
            self.offset = proposed
            self.error = q[:2]-self.origin+self.offset-measured
            request = limit(1.55*self.error + 1.20*rate, .32)
            self.prev += limit(request-self.prev, .025)
        return to_body(self.prev, h)

    def _fk(self, q):
        w = self.w
        w.qpos[:] = q
        mj.mj_fwdPosition(self.m, w)
        R = w.xmat[self.ref.torso].reshape(3, 3).copy()
        xyz = w.xpos[self.ref.torso].copy()
        return R, xyz, (w.site_xpos[self.sites]-xyz) @ R

    def _shift(self, p):
        # Reduce added horizontal speed near low, slow reference support feet.
        v = p[277:370].reshape(31, 3)
        weights = np.ones(31)
        for i, j in enumerate((6, 12)):
            z = self.w.site_xpos[self.toes[i], 2]
            stance = np.clip((.10-z)/.055, 0., 1.) * np.clip((.65-np.linalg.norm(v[j]))/.4, 0., 1.)
            self.support[i] += .40*(stance-self.support[i])
            weights[j-1:j+1] -= self.support[i] * np.array([.65, 1.])
        v[:, :2] += weights[:, None]*self.cmd

    def _contacts(self):
        hits = {}
        for c in self.w.contact:
            if c.dist < 0. and (self.m.geom_bodyid[c.geom1] in self.arm_ids or
                               self.m.geom_bodyid[c.geom2] in self.arm_ids):
                key = tuple(sorted((c.geom1, c.geom2)))
                hits[key] = min(hits.get(key, 0.), c.dist)
        return hits

    def _arms(self, q, h, joints, original, s, p):
        R, origin, palm = original
        w, ids = self.w, self.arm_ids
        xyz0 = w.xpos[ids]
        rot0 = w.xmat[ids].reshape(-1, 3, 3)
        existing = self._contacts()
        now = q.copy()
        now[7:] = joints
        measured = self._fk(now)[2]
        target = palm+self.palms
        goal = target.copy()
        for i in range(2):
            blend = min(1., np.linalg.norm(self.palms[i])/.04)
            goal[i] += blend*limit(.30*(target[i]-measured[i]), .035)
        goal = origin + goal @ R.T

        candidate = q.copy()
        candidate[22:] += self.dq
        for _ in range(4):
            self._fk(candidate)
            for i, site in enumerate(self.sites):
                arm = slice(i*7, (i+1)*7)
                qa = slice(22+i*7, 29+i*7)
                if not self.palms[i].any():
                    candidate[qa] = q[qa]
                    continue
                e = goal[i]-w.site_xpos[site]
                if np.linalg.norm(e) < .0005:
                    continue
                mj.mj_jacSite(self.m, w, self.jac, None, site)
                J = self.jac[:, 21+i*7:28+i*7]
                rest = .05*(q[qa]-candidate[qa])
                step = rest + J.T @ np.linalg.solve(J @ J.T + .0016*np.eye(3), e-J@rest)
                candidate[qa] = np.clip(candidate[qa]+np.clip(step, -.12, .12),
                                        self.lo[arm]+.01, self.hi[arm]-.01)

        prev = self.dq.copy()
        desired = np.clip(candidate[22:]-q[22:], -.58, .58)
        proposed = prev + np.clip(desired-prev, -.052, .052)
        active = np.repeat(self.palms.any(axis=1), 7) | (prev != 0.)
        # A moving video pose can already touch the torso. Never introduce a
        # penetrating pair or deepen existing arm contact. Fall back to teacher.
        for fraction in (1., .5, .25, 0.):
            angles = q[22:] + fraction*proposed
            if fraction:
                angles[active] = np.clip(angles[active], self.lo[active], self.hi[active])
            candidate[22:] = angles
            edited = self._fk(candidate)[2]
            if all(dist >= existing.get(key, 0.)-1e-6 for key, dist in self._contacts().items()):
                break
        self.backoff = fraction < 1.
        self.dq = candidate[22:]-q[22:]
        self.ik_error = np.linalg.norm(edited-target, axis=1)

        # Add causal velocity deltas to the moving teacher, never replace the
        # original 30 Hz features with a stationary per-frame encoding.
        delta = w.xpos[ids]-xyz0
        rot = w.xmat[ids].reshape(-1, 3, 3) @ rot0.transpose(0, 2, 1)
        omega = Rotation.from_matrix(rot @ self.last_rot.transpose(0, 2, 1)).as_rotvec()/DT
        self.last_vel += .30*((delta-self.last_xyz)/DT-self.last_vel)
        self.last_omega += .30*(omega-self.last_omega)
        self.last_xyz, self.last_rot = delta, rot
        s[15:29] += self.dq
        s[44:58] += (self.dq-prev)/DT
        updated = self.ref.features(candidate)["privileged_state"][0]
        heading = Rotation.from_euler("z", h).as_matrix()
        for i in range(2):
            a = slice(i*7, (i+1)*7)
            if not active[a].any():
                self.last_vel[a] = self.last_omega[a] = 0.
                continue
            b = slice(16+i*7, 23+i*7)
            r = slice(15+i*7, 22+i*7)
            p[1:91].reshape(30, 3)[r] = updated[1:91].reshape(30, 3)[r]
            p[91:277].reshape(31, 6)[b] = updated[91:277].reshape(31, 6)[b]
            p[277:370].reshape(31, 3)[b] += self.last_vel[a] @ heading
            p[370:].reshape(31, 3)[b] += self.last_omega[a] @ heading

    def _encode(self, s, p):
        return _z(self.ref.backward.run(["z"], {"state": s[None], "privileged_state": p[None]})[0][0])

    def _unedited(self, source, raw):
        # RZ04 z belongs to the original Teacher. It must never reach the 192M Actor.
        if not self.reencode:
            return raw.copy()
        if source.get("state") is None or source.get("privileged_state") is None:
            raise ValueError("192M needs the Teacher's same-frame B features")
        return self._encode(vector(source["state"], 64).astype(np.float32),
                            vector(source["privileged_state"], 463).astype(np.float32))

    def video(self, source, joints, velocity=(0., 0.), palms=None, *, xy=None, yaw=None,
              feedback=False, enabled=True):
        """Return z. palms is (left, right) XYZ offsets in the moving torso, metres.

        joints are measured XML-order angles. xy and yaw, when requested, must
        refer to the same estimator frame. A missing tick must be sent as None.
        """
        raw = _z(source["z"])  # keep the incoming packet validity check for both bundles
        if not enabled:
            self.reset()
            return self._unedited(source, raw)
        velocity = vector(velocity, 2)
        request = np.zeros((2, 3)) if palms is None else np.asarray(palms, dtype=float)
        if request.shape != (2, 3) or not np.isfinite(request).all():
            raise ValueError("expected two finite XYZ palm offsets")
        for i in range(2):
            self.palms[i] += limit(limit(request[i], .18)-self.palms[i], .005)
        editing = self.palms.any() or self.dq.any()
        if not editing and (self.last_vel.any() or self.last_omega.any()):
            self.last_vel.fill(0.)
            self.last_omega.fill(0.)
            self.ik_error.fill(0.)
            self.backoff = False
        if not (editing or feedback or velocity.any() or self.prev.any() or self.base is not None):
            return self._unedited(source, raw)
        if any(source.get(k) is None for k in ("qpos", "state", "privileged_state")):
            raise ValueError("video editing requires a teacher packet with B features")
        q = vector(source["qpos"], 36)
        h = _heading(q)
        self.cmd = self._translation(q, h, velocity, xy, yaw, feedback)
        if not self.cmd.any():
            self.support.fill(0.)
        if not editing and not self.cmd.any():
            return self._unedited(source, raw)
        s = vector(source["state"], 64).astype(np.float32)
        p = vector(source["privileged_state"], 463).astype(np.float32)
        original = self._fk(q)
        if self.cmd.any():
            self._shift(p)
        if editing:
            self._arms(q, h, vector(joints, 29), original, s, p)
        return self._encode(s, p)
