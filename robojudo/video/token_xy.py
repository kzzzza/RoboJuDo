"""Camera-horizontal coordinates from an existing HMR2 feature and a detector box."""
import numpy as np


class Projection:
    def __init__(self, intrinsic, up, height, size, *, distortion=None):
        K=np.asarray(intrinsic,float)
        g=np.asarray(up,float)
        if (K.shape!=(3,3) or g.shape!=(3,) or not np.isfinite(K).all()
                or not np.isfinite(g).all() or not .99<=np.linalg.norm(g)<=1.01
                or not .35<=height<=3.5 or g[1]>-.65 or not np.allclose(K[2],[0,0,1])
                or min(K[0,0],K[1,1])<=0 or abs(K[0,1])+abs(K[1,0])>1e-4
                or len(size)!=2 or not np.isfinite(size).all() or min(size)<32):
            raise ValueError('invalid calibrated camera')
        g=g/np.linalg.norm(g)
        right=np.cross([0.,0.,1.],g)
        right/=np.linalg.norm(right)
        axes=np.stack([right,np.cross(g,right),g],axis=1)
        self.lens = None
        if distortion is not None:
            import cv2
            d = np.asarray(distortion, dtype=float)
            if d.shape != (8,) or not np.isfinite(d).all():
                raise ValueError("invalid RGB distortion coefficients")
            self.lens = (cv2.undistortPoints, K, d)
        self.rays=np.linalg.inv(K).T@axes
        self.height=height
        self.focus=float(K[1,1])
        self.size=tuple(size)

    def features(self, b, cam):
        if b is None:
            return None
        b=np.asarray(b,float)
        if b.shape!=(4,) or not np.isfinite(b).all() or not np.isfinite(cam).all():
            return None
        x1,y1,x2,y2=b
        W,H=self.size
        w,h=x2-x1,y2-y1
        if (x1<0 or y1<0 or x2>W or y2>H or w<6 or h<max(H*.06,24)
                or not .18<cam[0]<2.8 or max(abs(cam[1]),abs(cam[2]))>1.6):
            return None
        # Undo the 1.2x square crop. The HMR weak-perspective head returns
        # scale, tx, ty in crop coordinates. No fitted SMPL mesh is needed.
        u,v=(x1+x2)*.5,(y1+y2)*.5
        scale=.6*max(h,w/.75)*cam[0]
        root_u=u+scale*cam[1]
        root_v=v+scale*(cam[2]-.20)
        z=self.focus/scale
        if not .4<z<12:
            return None
        if self.lens is None:
            ray=root_u*self.rays[0]+self.rays[2]
            pelvis=ray+root_v*self.rays[1]
            low=ray+y2*self.rays[1]
            high=ray+y1*self.rays[1]
        else:
            # Only rectify the three XY rays. Leave the detector, HMR2 and B inputs untouched.
            undistort, K, d = self.lens
            pixels = np.array([[root_u, root_v], [root_u, y2], [root_u, y1]], dtype=float)
            pixels = undistort(pixels.reshape(3, 1, 2), K, d, P=K).reshape(3, 2)
            if not np.isfinite(pixels).all():
                return None
            pelvis, low, high = pixels @ self.rays[:2] + self.rays[2]
        if pelvis[1]<.1:
            return None
        # During clipping or bad ground intersections, fall back to the
        # pose-derived range. Horizontal borders do not invalidate depth.
        ground=-self.height/low[2] if low[2]<-.035 and y2<H-1 else z
        ground=max(z*.65,min(ground,z*1.35))
        span=high[2]/max(high[1],.1)-low[2]/max(low[1],.1)
        depth=1.72/max(.05,span*low[1]) if y1>1 and y2<H-1 else z
        depth=max(z*.65,min(depth,z*1.35))
        return np.outer([z,ground,depth],pelvis[:2])*.8


class TokenXY(Projection):
    """Read-only estimate downstream of B. Reacquire without reversing history."""
    mode = 'hmr2'
    uses_visual = True

    def __init__(self, intrinsic, up, height, size, *, affine, bias, geometric, tau, distortion=None):
        super().__init__(intrinsic, up, height, size, distortion=distortion)
        self.affine=np.asarray(affine,dtype=float)
        self.bias=np.asarray(bias,dtype=float)
        self.geo=np.asarray(geometric,dtype=float)
        self.tau=float(tau)
        if (self.affine.shape!=(5,1024) or self.bias.shape!=(5,) or self.geo.shape!=(3,2)
                or not .02<=self.tau<=.20 or not all(np.isfinite(a).all() and np.max(abs(a))<8
                    for a in (self.affine,self.bias,self.geo))):
            raise ValueError("invalid visual readout arrays")
        self.reset()

    def reset(self):
        self.updated = False
        self.bad_frames=0
        self.disabled=True
        self.stamp=self.origin=self.reference=self.position=self.stage=None

    def update(self, root, box, stamp, *, visual):
        # A new origin, a held estimate or a bad token is not a measured update.
        self.updated = False
        root=np.asarray(root,float)
        if root.shape!=(3,) or not np.isfinite(root).all() or not np.isfinite(stamp):
            raise ValueError("invalid root/clock")
        dt=0. if self.stamp is None else stamp-self.stamp
        if self.stamp is not None and dt<=0.:
            raise ValueError("non-increasing capture time")
        obs=None
        if visual is not None and box is not None:
            if hasattr(visual,"detach"):
                visual=visual.detach().float().cpu().numpy()
            f=np.asarray(visual,float)
            if f.shape!=(1024,):
                raise ValueError("expected one HMR2 image token")
            if np.isfinite(f).all():
                cam=self.affine@f+self.bias
                coord=self.features(box,cam)
                if coord is not None:
                    obs=(coord*self.geo).sum(0)+cam[3:]
        if self.position is None:
            self.position=root[:2].copy()
        if dt>.25:
            self.disabled=True
        self.stamp=stamp
        if obs is None:
            self.bad_frames+=1
            self.disabled=self.disabled or self.bad_frames>=5
        else:
            self.bad_frames=0
            if self.disabled:
                self.origin=obs
                self.reference=self.position.copy()
                self.stage=self.reference.copy()
                self.disabled=False
            else:
                alpha=-np.expm1(-dt/self.tau)
                self.stage+=alpha*(self.reference+obs-self.origin-self.stage)
                # Range is noisier than lateral motion. Apply smooth shrinkage
                # near the last acquisition anchor with a 7 cm noise scale.
                # No finite dead band, no clipping of sustained displacements.
                goal=self.stage-self.reference
                y2=goal[1]**2
                goal[1]*=y2/(y2+.07**2)
                step=alpha*(goal+self.reference-self.position)
                step[1]*=.55+.45*y2/(y2+.10**2)
                self.position+=step*min(1.,2.5*dt/max(1.e-9,float(np.linalg.norm(step))))
                self.updated = bool(np.isfinite(self.position).all())
        return self.position.copy()
