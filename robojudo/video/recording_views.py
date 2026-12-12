"""Display-only teacher alignment and paired follow/fixed recording cameras.

Nothing here runs in vision/control or mutates the original reference packets.
Fixed cameras stay above the initial XY, with a shared expanding lens, so world
motion remains visible on the same scale even when either robot drifts away.
"""
import numpy as np


def yaw_wxyz(quaternion):
    w, x, y, z = quaternion
    return np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


class HeadingAlignment:
    """One immutable SE(2) transform per explicit B reset; preserve height/roll/pitch."""

    def __init__(self, reference, actual_position, actual_quaternion):
        self.reference_origin = np.asarray(reference['root_position'], dtype=float).copy()
        self.actual_origin = np.asarray(actual_position, dtype=float).copy()
        self.yaw = float(yaw_wxyz(actual_quaternion) - yaw_wxyz(reference['root_quaternion']))
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.rotation = np.array([[c, -s], [s, c]])
        self.reference_frame = reference['source_frame_id']
        self.reference_session = reference['session_id']

    def apply(self, reference):
        p = np.asarray(reference['root_position'], dtype=float).copy()
        p[:2] = self.actual_origin[:2] + self.rotation @ (p[:2] - self.reference_origin[:2])
        # Left multiply by world yaw: don't discard Decoder pitch/roll or later yaw changes.
        w, x, y, z = reference['root_quaternion']
        c, s = np.cos(self.yaw/2), np.sin(self.yaw/2)
        q = [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
        return {**reference, 'root_position': p.tolist(), 'root_quaternion': q}

    def metadata(self):
        return dict(yaw_offset_rad=self.yaw, reference_origin=self.reference_origin.tolist(),
                    simulation_origin=self.actual_origin.tolist(), source_frame_id=self.reference_frame,
                    session_id=self.reference_session, scope='display only; fixed until next explicit B reset',
                    height='raw Decoder height preserved')


class ComparisonViews:
    """Render two views from one snapshot, never stepping dynamics."""

    def __init__(self, model, renderer, origin, initial_yaw):
        import mujoco
        self.mj, self.model, self.renderer = mujoco, model, renderer
        self.origin = np.asarray(origin, dtype=float).copy()
        self.initial_yaw = float(initial_yaw)
        self.follow = mujoco.MjvCamera()
        self.follow.distance, self.follow.elevation = 2.8, -12.
        self.follow.azimuth = np.rad2deg(initial_yaw) + 180.
        self.fixed = mujoco.MjvCamera()
        self.fixed.lookat[:] = [*self.origin[:2], .7]
        self.fixed.distance, self.fixed.elevation, self.fixed.azimuth = 8., -90., 90.
        self.fixed_height = self.fixed.lookat[2] + self.fixed.distance
        self.fixed_fov = 45.
        self.last_grid_step = .5
        self.robot_geoms = np.flatnonzero(model.geom_bodyid != 0)
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1:
            raise ValueError('Comparison recording needs exactly one free robot root')
        self.root_address = int(model.jnt_qposadr[free[0]])

    def required_fov(self, data):
        # A conservative circle about the fixed optical axis encloses every
        # robot geom's bounding sphere, independent of camera horizontal axes.
        ids = self.robot_geoms
        radii = self.model.geom_rbound[ids]
        points = data.geom_xpos[ids]
        radius = np.linalg.norm(points[:, :2] - self.origin[:2], axis=1) + radii + .25
        depth = np.maximum(.01, self.fixed_height - points[:, 2] - radii)
        aspect = self.renderer.width / self.renderer.height
        tangent = float(np.max(radius / depth)) / min(1., aspect)
        return float(np.clip(np.rad2deg(2*np.arctan(tangent)), 45., 175.))

    def _plain_floor(self):
        # Remove grid textures from model-supplied floors in BOTH views. The
        # fixed view gets the same metric overlay for both robot models below.
        for i in range(self.renderer.scene.ngeom):
            g = self.renderer.scene.geoms[i]
            if (g.objtype == self.mj.mjtObj.mjOBJ_GEOM and g.objid >= 0
                    and self.model.geom_bodyid[g.objid] == 0):
                if g.type == self.mj.mjtGeom.mjGEOM_PLANE:
                    g.matid = -1
                    if hasattr(g, 'texid'):  # Older MuJoCo exposes texture here.
                        g.texid = -1
                    g.rgba[:] = [.88, .9, .92, .6]
                else:
                    g.rgba[3] = 0
                    g.transparent = True

    def _line(self, start, end, width, color, arrow=False):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError('Comparison grid exceeds rendering geometry capacity')
        g = scene.geoms[scene.ngeom]
        self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                            np.zeros(3), np.eye(3).ravel(), np.asarray(color, dtype=float))
        kind = self.mj.mjtGeom.mjGEOM_ARROW if arrow else self.mj.mjtGeom.mjGEOM_CAPSULE
        self.mj.mjv_connector(g, kind, width if arrow else .004*width, np.asarray(start), np.asarray(end))
        scene.ngeom += 1
        return g

    def _grid(self):
        half = self.fixed_height * np.tan(np.deg2rad(self.fixed_fov / 2))
        half *= max(1., self.renderer.width / self.renderer.height)
        # Keep metric spacing .5m normally; label coarser grids for extreme drift.
        self.last_grid_step = .5 * max(1., 2.**np.ceil(np.log2(max(1., half / 20))))
        extent = np.ceil((half + 1) / self.last_grid_step) * self.last_grid_step
        x, y = self.origin[:2]
        for d in np.arange(-extent, extent + .1*self.last_grid_step, self.last_grid_step):
            self._line([x+d, y-extent, .006], [x+d, y+extent, .006], 1, [.5,.54,.58,1])
            self._line([x-extent, y+d, .006], [x+extent, y+d, .006], 1, [.5,.54,.58,1])
        self._line([x-.25,y,.015], [x+.25,y,.015], 4, [1,.3,.05,1]).label = 'START'
        self._line([x,y-.25,.015], [x,y+.25,.015], 4, [1,.3,.05,1])
        self._line([x,y,.02], [x+.7*np.cos(self.initial_yaw), y+.7*np.sin(self.initial_yaw),.02],
                   .025, [1,.3,.05,1], arrow=True)

    def render(self, data, *, fixed=False, fov=None):
        self.follow.lookat[:] = data.qpos[self.root_address:self.root_address+3]
        camera = self.fixed if fixed else self.follow
        self.fixed_fov = max(self.fixed_fov, fov or 45.)
        original_fov = float(self.model.vis.global_.fovy)
        try:
            self.model.vis.global_.fovy = self.fixed_fov if fixed else 45.
            self.renderer.update_scene(data, camera=camera)
            self._plain_floor()
            if fixed:
                self._grid()
            return self.renderer.render().copy()
        finally:
            self.model.vis.global_.fovy = original_fov

    def metadata(self):
        return dict(fixed_lookat=self.fixed.lookat.tolist(), fixed_distance=self.fixed.distance,
                    fixed_elevation=self.fixed.elevation, fixed_azimuth=self.fixed.azimuth,
                    fixed_fov_degrees=self.fixed_fov, grid_step_m=self.last_grid_step,
                    origin=self.origin.tolist())
