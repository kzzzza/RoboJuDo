"""Causal root XY readout for a fixed, calibrated, unmirrored camera.

Inputs are in the post-rotation detector frame. Horizontal axes are image
right and away from the camera, matching the decoder before yaw alignment.
No environment or file access in the streaming path.
"""
import math
import numpy as np


def configured():
    """Explicit opt-in. Camera calibration must describe the detector input."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import io

    name = os.environ.get("RGB_BFM_XY_CONFIG")
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        raise ValueError("RGB_BFM_XY_CONFIG must be absolute")
    obj = json.loads(path.read_text(encoding="utf-8"))
    schema = obj.get("schema")
    if schema not in ("rgb-bfm-fixed-camera-v1", "rgb-bfm-box-displacement-v1",
                      "rgb-bfm-hmr2-xy-v1"):
        raise ValueError("unknown XY calibration schema")
    weights = path.parent / obj['coefficients']
    token_schema = schema == "rgb-bfm-hmr2-xy-v1"
    if weights.stat().st_size > (65536 if token_schema else 4096):
        raise ValueError("unexpected XY coefficients")
    payload = weights.read_bytes()
    if hashlib.sha256(payload).hexdigest() != obj["sha256"]:
        raise ValueError("XY coefficient digest mismatch")
    if token_schema:
        from .token_xy import TokenXY
        with np.load(io.BytesIO(payload), allow_pickle=False) as w:
            if set(w.files) != {"affine","bias","geometric","tau"}:
                raise ValueError("unexpected HMR2 readout payload")
            return TokenXY(obj["intrinsic"], obj["up"], obj["height_m"],
                           obj["image_size"], **dict(w))
    w = np.load(io.BytesIO(payload), allow_pickle=False)
    if schema == "rgb-bfm-box-displacement-v1":
        return BoxDisplacement(obj["intrinsic"], obj["up"], obj["height_m"],
                               w, obj["image_size"]).sensor
    return CameraXY(obj["intrinsic"], obj["up"], obj["height_m"], w, obj["image_size"])


class CameraXY:
    def __init__(self, intrinsic, up, height, coefficients, image_size, tau=.105):
        k = np.asarray(intrinsic, dtype=float)
        g = np.asarray(up, dtype=float)
        w = np.asarray(coefficients, dtype=float)
        self.size = np.asarray(image_size,dtype=float)
        if (k.shape != (3,3) or g.shape != (3,) or w.shape != (4,2)
                or self.size.shape!=(2,) or not np.isfinite(self.size).all() or self.size.min()<32
                or not np.isfinite(k).all() or not np.isfinite(g).all()
                or not np.isfinite(w).all() or np.max(abs(w))>2 or not .02 <= tau <= .4
                or not .35 <= height <= 3.5 or not .99 <= np.linalg.norm(g) <= 1.01
                or g[1] > -.65 or k[0,0]<=0 or k[1,1]<=0
                or not np.allclose(k[2], [0,0,1])):
            raise ValueError("invalid camera, calibration or coefficients")
        g = g/np.linalg.norm(g)
        right = np.cross([0.,0.,1.],g)
        right /= np.linalg.norm(right)
        self.rays = np.linalg.inv(k).T @ np.stack([right, np.cross(g,right),g], axis=1)
        self.mode = 'fusion'
        self.height = float(height)
        self.coef = w.copy()
        self.tau = float(tau)
        self.reset()

    def reset(self):
        self.first = self.prev = self.stamp = self.estimate = None
        self.bad_frames = 0
        self.disabled = False

    def measure(self, root, box):
        if box is None:
            return None
        b = np.asarray(box,dtype=float)
        if b.shape != (4,) or not np.isfinite(b).all():
            return None
        x1,y1,x2,y2 = b
        width,height = self.size
        if (x1<1 or y1<1 or x2>width-1 or y2>height-1
                or x2-x1<6 or y2-y1<max(24,height*.08)):
            return None
        u = (x1+x2)*.5
        ray = u*self.rays[0]+self.rays[2]
        low = ray+y2*self.rays[1]
        high = ray+y1*self.rays[1]
        if low[2]>=-.04 or min(low[1],high[1])<=.15:
            return None
        # Ground intersection of the bottom ray. Estimate range independently
        # using angular extent, with and without decoded vertical motion.
        plane = -self.height*low[:2]/low[2]
        span = high[2]/high[1] - low[2]/low[1]
        if span<.08 or not .35 < plane[1]<12.:
            return None
        upright = low[:2]*(1.72/(span*low[1]))
        bent = upright * max(.62,min(1.12,1.+(root[2]-.78)/1.38))
        return np.stack([root[:2],plane,upright,bent])

    def update(self, root, box, stamp):
        root = np.asarray(root,dtype=float)
        if root.shape!=(3,) or not np.isfinite(root).all() or not math.isfinite(stamp):
            raise ValueError("invalid input")
        dt = 0 if self.stamp is None else stamp-self.stamp
        if self.stamp is not None and dt<=0:
            raise ValueError("non-increasing sample time")
        if dt>.25:
            self.disabled=True
        self.stamp=stamp
        obs = None if self.disabled else self.measure(root,box)
        if self.prev is None:
            self.estimate=root[:2].copy()
            self.first=obs
            self.disabled=obs is None
        else:
            raw_step=root[:2]-self.prev
            if obs is None:
                # Keep the last correction constant during lost observations.
                self.estimate+=raw_step
                self.bad_frames+=1
                if self.bad_frames>=5:
                    self.disabled=True
            else:
                self.bad_frames=0
                target=self.first[0]+((obs-self.first)*self.coef).sum(0)
                step=-math.expm1(-dt/self.tau)*(target-self.estimate)
                self.estimate+=step*min(1., 2.50*dt/max(float(np.linalg.norm(step)),1.e-12))
        self.prev=root[:2].copy()
        return self.estimate.copy()


class BoxDisplacement:
    """G1-scale displacement in camera-horizontal axes, with no pose inputs.

    update() consumes only xyxy and the detector clock. Before reset, a
    disabled sensor keeps its last displacement. Inspect disabled/bad_frames
    separately. This diagnostic has no connection to the controller.
    """
    def __init__(self, intrinsic, up, height_m, coefficients, image_size):
        w = np.asarray(coefficients, dtype=float)
        if w.shape != (2, 2):
            raise ValueError("need two features per axis")
        params = np.zeros((4, 2))
        params[1:3] = w
        self.sensor = CameraXY(intrinsic, up, height_m, params, image_size)
        self.sensor.mode = 'box'

    def reset(self):
        self.sensor.reset()

    @property
    def disabled(self):
        return self.sensor.disabled

    @property
    def bad_frames(self):
        return self.sensor.bad_frames

    def update(self, box, stamp):
        return self.sensor.update((0., 0., .78), box, stamp)
