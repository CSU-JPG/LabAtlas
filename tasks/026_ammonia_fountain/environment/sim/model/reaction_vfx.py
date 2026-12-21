"""Clear water column, impingement, wall flow and pool for the ammonia fountain."""

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from . import beaker_liquid

# Flask internal geometry (from ammonia_fountain_apparatus/.source/apparatus_geometry.json)
FLASK_ZC = 0.258
FLASK_RI = 0.0466
FLASK_RNI = 0.01195
FLASK_Z_BOTTOM = 0.1868
FLASK_Z_NECK_JOIN = FLASK_ZC - math.sqrt(FLASK_RI ** 2 - FLASK_RNI ** 2)
NOZZLE_TIP_Z = 0.2540
NOZZLE_BORE_RADIUS = .00085

BEAKER_R_INNER = beaker_liquid.RADIUS
BEAKER_FLOOR_Z = beaker_liquid.BOTTOM


def nozzle_outer_radius(z):
    return float(np.interp(z, [0.22618, NOZZLE_TIP_Z], [0.0032, 0.0014]))


def _build_flask_level_table():
    zs = np.linspace(FLASK_Z_BOTTOM, FLASK_ZC + FLASK_RI - 0.0005, 400)
    vols = np.zeros_like(zs)
    for i in range(1, len(zs)):
        zm = 0.5 * (zs[i - 1] + zs[i])
        if zm <= FLASK_Z_NECK_JOIN:
            r = FLASK_RNI
        else:
            r = math.sqrt(max(0.0, FLASK_RI ** 2 - (zm - FLASK_ZC) ** 2))
        r_noz = nozzle_outer_radius(zm) if zm <= NOZZLE_TIP_Z else 0.0
        area = max(0.0, math.pi * (r * r - r_noz * r_noz))
        vols[i] = vols[i - 1] + area * (zs[i] - zs[i - 1]) * 1e6
    return zs, vols


FLASK_Z_GRID, FLASK_VOL_GRID = _build_flask_level_table()


def flask_z_from_ml(vol_ml):
    return float(np.interp(max(0.0, float(vol_ml)), FLASK_VOL_GRID, FLASK_Z_GRID))


def flask_r_at_z(z):
    if z <= FLASK_Z_NECK_JOIN:
        return FLASK_RNI
    return math.sqrt(max(1e-7, FLASK_RI ** 2 - (z - FLASK_ZC) ** 2))


def beaker_z_from_ml(vol_ml):
    return beaker_liquid.surface_height(np.array([0.,0.,1.]),vol_ml)


def _quat_from_z_dir(vx, vy, vz):
    vmag = math.sqrt(vx * vx + vy * vy + vz * vz)
    if vmag < 1e-8:
        return Gf.Quath(1.0, 0.0, 0.0, 0.0)
    ux, uy, uz = vx / vmag, vy / vmag, vz / vmag
    if uz < -0.9998:
        return Gf.Quath(0.0, 1.0, 0.0, 0.0)
    w = 1.0 + uz
    x = -uy
    y = ux
    qmag = math.sqrt(w * w + x * x + y * y)
    return Gf.Quath(w / qmag, x / qmag, y / qmag, 0.0)


def _closed_ring_faces_normals(pts, n_rings, n_u, *, open_center=False):
    faces = []
    first = 0 if open_center else 1
    if not open_center:
        for iu in range(n_u):
            faces.append([0, 1 + (iu + 1) % n_u, 1 + iu])
    for ring in range(n_rings if open_center else n_rings - 1):
        r0 = first + ring * n_u
        r1 = first + ((ring + 1) % n_rings) * n_u
        for iu in range(n_u):
            j = (iu + 1) % n_u
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    if not open_center:
        top = first + (n_rings - 1) * n_u
        for iu in range(n_u):
            faces.append([top + iu, top + (iu + 1) % n_u, len(pts) - 1])

    triangles = np.asarray([f for f in faces if len(f) == 3])
    quads = np.asarray([f for f in faces if len(f) == 4])
    v_nrm = np.zeros_like(pts)
    for indices in (triangles, quads):
        if not len(indices):
            continue
        a, b, c = (pts[indices[:, j]] for j in range(3))
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        np.add.at(v_nrm, indices.ravel(), np.repeat(normals, indices.shape[1], axis=0))
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))
    return faces, v_nrm[np.asarray([vertex for face in faces for vertex in face])]


def build_beaker_liquid_geom(z_level):
    nu, nr = 56, 18
    r_max = BEAKER_R_INNER
    pts = [np.array([0.0, 0.0, BEAKER_FLOOR_Z])]
    z_wall_top = z_level - 0.0008
    for zz in (BEAKER_FLOOR_Z + 0.0008, 0.5 * (BEAKER_FLOOR_Z + z_wall_top), z_wall_top):
        for iu in range(nu):
            a = math.tau * iu / nu
            pts.append(np.array([r_max * math.cos(a), r_max * math.sin(a), zz]))

    for ir in range(nr):
        u = 1.0 - ir / nr
        rr = max(0.0012, u * r_max)
        men = 0.0012 * math.exp(-(1.0 - u) / 0.085)
        for iu in range(nu):
            a = math.tau * iu / nu
            pts.append(np.array([rr * math.cos(a), rr * math.sin(a), z_level + men]))

    pts.append(np.array([0.0, 0.0, z_level]))
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, 3 + nr, nu)
    k = 0
    for f in faces:
        for vid in f:
            if vid == 0 or pts[vid][2] <= BEAKER_FLOOR_Z + 1e-4:
                fv_norms[k] = np.array([0.0, 0.0, -1.0])
            k += 1
    return pts, faces, fv_norms


def build_flask_pool_geom(z_pool, disturbance=0.0, t_fountain=0.0, wall_return=0.0):
    nu = 72
    z_floor = FLASK_Z_BOTTOM + 0.00025
    z_pool = np.clip(float(z_pool), z_floor + 0.0015, FLASK_ZC + FLASK_RI - 0.004)
    phi = np.linspace(0.0, math.tau, nu, endpoint=False)
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    z_hood = NOZZLE_TIP_Z + 0.00018
    submerged = z_pool > z_hood + 0.00030
    hole_end = z_hood if submerged else z_pool
    pts = [[0.0, 0.0, z_hood]] if submerged else []
    rings = 0

    def ring(radius, z):
        nonlocal rings
        pts.extend(zip(radius * cos_phi, radius * sin_phi, np.broadcast_to(z, phi.shape)))
        rings += 1

    # Bore up to the end of the solid nozzle, even as the pool rises over it.
    for z in np.linspace(hole_end, z_floor, 10):
        ring(nozzle_outer_radius(z) + 0.00024, z)
    for z in np.linspace(z_floor, z_pool - 0.00042, 36):
        ring(flask_r_at_z(z) - 0.00034, z)

    r_top = flask_r_at_z(z_pool) - 0.00034
    r_inner = 0.0 if submerged else nozzle_outer_radius(hole_end) + 0.00024
    for u in np.linspace(1.0, 0.0, 22, endpoint=False):
        radius = r_inner + (r_top - r_inner) * u
        meniscus = 0.00070 * math.exp(-(1.0 - u) / 0.075)
        envelope = math.sin(math.pi * u) * math.exp(-radius / 0.030)
        wave = envelope * disturbance * (
            0.00075 * math.sin(480.0 * radius - 23.0 * t_fountain)
            + 0.00037 * np.cos(3.0 * phi - 5.0 * t_fountain)
            + 0.00024 * np.sin(630.0 * (radius - .004*np.cos(phi + 3.7*t_fountain))
                               - 31.0*t_fountain)
        )
        wall_envelope = math.sin(math.pi * u) * math.exp(-((u - .79) / .22)**2)
        wall_wave = .00095 * wall_return * wall_envelope * (
            np.sin(540. * (r_top - radius) - 23. * t_fountain + 4. * phi)
            + .36 * np.cos(7. * phi + 16. * t_fountain)
        )
        ring(radius, z_pool + meniscus + wave + wall_wave)
    if submerged:
        pts.append([0.0, 0.0, z_pool])
    pts = np.asarray(pts)
    faces, normals = _closed_ring_faces_normals(pts, rings, nu, open_center=not submerged)
    return pts, faces, normals


def build_swept_tube_geom(points, radii, n_u=24, sphere_center=None):
    pts_c = np.asarray(points, dtype=float)
    n_p = len(pts_c)
    tangents = np.zeros_like(pts_c)
    tangents[0] = pts_c[1] - pts_c[0]
    tangents[-1] = pts_c[-1] - pts_c[-2]
    if n_p > 2:
        tangents[1:-1] = pts_c[2:] - pts_c[:-2]
    tangents /= np.maximum(1e-12, np.linalg.norm(tangents, axis=1, keepdims=True))

    ref = np.array([1.0, 0.0, 0.0]) if abs(float(tangents[0, 0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    n_vec = np.cross(tangents[0], ref)
    n_vec /= max(1e-12, np.linalg.norm(n_vec))

    pts = [pts_c[0].copy()]
    for i in range(1, n_p - 1):
        t = tangents[i]
        n_vec = n_vec - np.dot(n_vec, t) * t
        nn = float(np.linalg.norm(n_vec))
        if nn < 1e-9:
            ref2 = np.array([1.0, 0.0, 0.0]) if abs(float(t[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
            n_vec = np.cross(t, ref2)
            nn = float(np.linalg.norm(n_vec))
        n_vec /= max(1e-12, nn)
        if sphere_center is not None:
            radial = pts_c[i] - sphere_center
            radial -= np.dot(radial, t) * t
            n_vec = radial / np.linalg.norm(radial)
        b_vec = np.cross(t, n_vec)
        rr = float(radii[i])
        for iu in range(n_u):
            a = math.tau * iu / n_u
            pts.append(pts_c[i] + rr * (math.cos(a) * n_vec * (0.16 if sphere_center is not None else 1.0) + math.sin(a) * b_vec))
    pts.append(pts_c[-1].copy())
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, n_p - 2, n_u)
    return pts, faces, fv_norms


def build_fountain_jet_geom(z_apex, speed_mps=1.0, t_fountain=0.0, n_z=54, n_u=24,
                            z_start=NOZZLE_TIP_Z - .0002):
    """Maintain a coherent jet at the nozzle and widen where gravity slows it."""
    zs = np.linspace(z_start, z_apex, n_z + 2)
    z_relative = zs - z_start
    speed = np.sqrt(np.maximum((.44 * speed_mps)**2, speed_mps**2 - 2 * 9.81 * z_relative))
    travel = (2.0 * z_relative / (speed_mps + speed) - t_fountain)
    variation = 2.0 * math.pi * travel
    u = np.linspace(0.0, 1.0, len(zs))
    envelope = .00135 * u**1.35
    sway_x = envelope * (.63 * np.sin(9.7*variation) + .37 * np.sin(16.3*variation + 1.3))
    sway_y = envelope * (.65 * np.cos(11.3*variation) + .35 * np.cos(18.1*variation))
    points = np.column_stack((sway_x, sway_y, zs))
    radii = NOZZLE_BORE_RADIUS * np.sqrt(speed_mps / speed)
    radii *= 1.0 + u * (.25 * np.sin(27.0 * variation) + .13 * np.cos(44.0 * variation))
    return build_swept_tube_geom(points, radii, n_u=n_u)


def build_uv_sphere_geom(radius=1.0, n_lat=10, n_lon=14):
    pts = [np.array([0.0, 0.0, -radius])]
    for il in range(1, n_lat):
        th = -0.5 * math.pi + math.pi * il / n_lat
        z = radius * math.sin(th)
        rr = radius * math.cos(th)
        for ip in range(n_lon):
            a = math.tau * ip / n_lon
            pts.append(np.array([rr * math.cos(a), rr * math.sin(a), z]))
    pts.append(np.array([0.0, 0.0, radius]))
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, n_lat - 1, n_lon)
    return pts, faces, fv_norms


def _apply_mesh(mesh, pts, faces, fv_norms):
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([vid for f in faces for vid in f])
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(fv_norms.astype(np.float32)))
    mesh.SetNormalsInterpolation("faceVarying")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    mesh.CreateOrientationAttr("rightHanded")


class ReactionVFX:
    """Fast incremental procedural VFX updater for Colorless Ammonia Fountain."""

    def __init__(self, stage, siphon_points_local):
        self.stage = stage
        self.set_siphon_path(siphon_points_local)

        exp_base = "/World/Experiment"
        app_root = exp_base + "/AmmoniaApparatus"
        beaker_root = exp_base + "/WaterBeaker"

        self.beaker_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(beaker_root + "/TaskLiquid"))
        self.siphon_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(app_root + "/SiphonLiquidColumn"))
        self.jet_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(app_root + "/FountainJet"))
        self.aero_inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(app_root + "/JetAeration"))
        self.pool_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(app_root + "/FlaskPoolLiquid"))
        self.spray_inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(app_root + "/FountainSpray"))
        self.bubble_inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(app_root + "/FountainBubbles"))
        self.init_inst = UsdGeom.PointInstancer(stage.GetPrimAtPath(app_root + "/InitiatorSpray"))

        self.sh_pool = UsdShade.Shader(stage.GetPrimAtPath(exp_base + "/Materials/FlaskPoolMat/FountainShader"))
        bulb = stage.GetPrimAtPath(exp_base + "/Preparation/FountainStopper/DropperBulb")
        self._init_bulb_scale = next(op for op in UsdGeom.Xformable(bulb).GetOrderedXformOps()
                                     if op.GetOpType() == UsdGeom.XformOp.TypeScale)
        self._last_beaker_sig = None

        rng = np.random.default_rng(39)
        # Lifetimes and azimuths are time-stable. Each group is refreshed as
        # new water arrives at the impingement point.
        n = 144
        self.wall_phase = rng.uniform(0., 1., n)
        self.wall_phi = rng.uniform(0., math.tau, n)
        self.wall_size = rng.uniform(.00043, .00091, n)
        self.wall_speed = rng.uniform(.78, 1.72, n)
        n = 144
        self.air_phase = rng.uniform(0., 1., n)
        self.air_phi = rng.uniform(0., math.tau, n)
        self.air_size = rng.uniform(.00039, .00092, n)
        self.air_speed = rng.uniform(.035, .31, n)
        self.air_down = rng.uniform(.025, .31, n)

        # Fine effervescent rising micro-bubbles inside clear pool
        self._n_bubbles = 36
        self._bb_r = (rng.uniform(0.0, 1.0, self._n_bubbles) ** 1.95) * 0.028 + 0.0014
        self._bb_phi = rng.uniform(0.0, math.tau, self._n_bubbles)
        self._bb_phase = rng.uniform(0.0, 1.0, self._n_bubbles)
        self._bb_speed = rng.uniform(0.032, 0.085, self._n_bubbles)
        self._bb_rad = rng.uniform(0.00015, 0.00042, self._n_bubbles)

    def set_siphon_path(self, points):
        self.siphon_pts = np.asarray(points, dtype=float)
        diffs = np.linalg.norm(np.diff(self.siphon_pts, axis=0), axis=1)
        self.siphon_arc = np.concatenate([[0.0], np.cumsum(diffs)])
        self.siphon_len = float(self.siphon_arc[-1])

    def _set_vis(self, prim, visible):
        prim.GetAttribute("visibility").Set("inherited" if visible else "invisible")

    @staticmethod
    def _droplets(instancer, points, radii, visible, stretch, directions=None):
        size = radii[:, None] * stretch
        ids = np.arange(len(points), dtype=np.int64)
        if directions is None:
            orientations = [Gf.Quath(1., 0., 0., 0.)] * len(points)
        else:
            orientations = [_quat_from_z_dir(*axis) for axis in directions]
        with Sdf.ChangeBlock():
            if len(instancer.GetProtoIndicesAttr().Get()) != len(points):
                instancer.GetProtoIndicesAttr().Set(Vt.IntArray(len(points), 0))
                instancer.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(ids))
            instancer.GetInvisibleIdsAttr().Set(Vt.Int64Array.FromNumpy(ids[~visible]))
            instancer.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            instancer.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(size.astype(np.float32)))
            instancer.GetOrientationsAttr().Set(orientations)

    def _splash(self, t, pool_z, jet_z, impact, wetting, draining, power, rise, nozzle, landed):
        # Water sheds from the climbing jet before it touches the crown,
        # then fans out and returns through the air and along the glass.
        emission = max(0., t - rise)
        air_age = ((emission * 2.85 + self.air_phase) % 1.) / 2.85
        phi = self.air_phi + .30 * (emission - air_age)
        crown_speed = self.air_speed * (.52 + .75 * impact)
        reach = .0014 + crown_speed * air_age
        air_z = jet_z - .0017 - self.air_down * air_age - .5 * 9.81 * air_age**2
        air = np.column_stack((reach * np.cos(phi) + nozzle[0] * .4,
                               reach * np.sin(phi) + nozzle[1] * .4, air_z))
        room = np.where(air_z < FLASK_Z_NECK_JOIN, FLASK_RNI,
                        np.sqrt(np.maximum(0., FLASK_RI**2 - (air_z - FLASK_ZC)**2)))
        speed = self.air_down + 9.81 * air_age
        fall_directions = np.column_stack((crown_speed * np.cos(phi), crown_speed * np.sin(phi), -speed))
        pulse = .84 + .16 * np.sin(17. * (emission - air_age) + 3. * self.air_phi)
        supply = min(1., 1.5 * power + 2.6 * impact)
        airborne = ((air_age < emission) & (reach + self.air_size + .0005 < room)
                    & (air_z > pool_z + 1.35 * self.air_size) & (air_z > FLASK_Z_BOTTOM + .0015)
                    & (self.air_phase < pulse * supply) & (pool_z < nozzle[2]))

        wall_age = ((t * (1.01 + .18 * self.wall_speed) + self.wall_phase) % 1.) * .82
        theta = .065 + self.wall_speed * wall_age + 3.9 * wall_age**2
        phi = self.wall_phi + .21 * np.sin(2.8 * theta + self.wall_phi) + .18 * (t - wall_age)
        # Brief elongated beads carry the return down the wall between detached drops.
        trail = wetting * (self.wall_phase < .19) * (.32 + .68 * impact)
        radius = FLASK_RI - self.wall_size - .00029 - .00044 * trail
        ring = radius * np.sin(theta)
        wall_z = FLASK_ZC + radius * np.cos(theta)
        film = np.column_stack((ring * np.cos(phi), ring * np.sin(phi), wall_z))
        tangents = np.column_stack((np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)))
        supply = min(1., 3.4 * impact + .30 * wetting) * max(0., 1. - draining)
        wall = ((wall_z > pool_z + .65 * self.wall_size) & (theta < .14 + 2.76 * wetting)
                & (theta < 2.84) & (self.wall_phase < supply))
        bead_width = .87 - .17 * trail
        bead_shape = np.column_stack((bead_width, bead_width, 1.65 + 6.4 * trail))
        self._droplets(self.aero_inst, film, self.wall_size, wall, bead_shape, tangents)

        # The smaller upward splashes start at the surface where return water arrives.
        phase = self.air_phase[:56]
        phi = self.air_phi[:56]
        age = ((t * 5.1 + phase) % 1.) / 5.1
        lift = (.16 + self.air_speed[:56]) * (.62 + .62 * landed)
        ru = (0.16 + .61 * phase) * flask_r_at_z(pool_z) + age * .061
        h = age * (lift - .5 * 9.81 * age)
        surface = np.column_stack((ru * np.cos(phi), ru * np.sin(phi), pool_z + h))
        wet = ((h > .00048) & (ru < flask_r_at_z(pool_z) - .0015)
               & (phase < landed) & (pool_z > FLASK_Z_BOTTOM + .0017))
        stretch = np.r_[1.22 + np.minimum(1.36, .84 * speed), np.full(len(phase), 1.2)]
        rise_directions = np.column_stack((.061 * np.cos(phi), .061 * np.sin(phi), lift - 9.81 * age))
        shape = np.column_stack((np.ones(len(stretch)), np.ones(len(stretch)), stretch))
        self._droplets(self.spray_inst, np.vstack((air, surface)),
                       np.r_[self.air_size, .68 * self.air_size[:56]],
                       np.r_[airborne, wet], shape, np.vstack((fall_directions, rise_directions)))


    def sync(self, state):
        # The water plane is horizontal in world space, even when the beaker tips.
        b_ml = float(state["beaker_ml"])
        up = state["beaker_up"]
        upright = np.linalg.norm(up[:2]) < .0005 and up[2] > 0
        sig_b = (round(b_ml,3), None if upright else tuple(np.round(up,4)))
        if sig_b != self._last_beaker_sig:
            surface = None
            if b_ml > .03:
                if upright:
                    surface = build_beaker_liquid_geom(beaker_z_from_ml(b_ml))
                else:
                    surface = beaker_liquid.tilted_surface(up,beaker_liquid.surface_height(up,b_ml))
            self._set_vis(self.beaker_mesh.GetPrim(), surface is not None)
            if surface is not None:
                with Sdf.ChangeBlock():
                    _apply_mesh(self.beaker_mesh,*surface)
            self._last_beaker_sig = sig_b

        # 2. Initiator bulb visual squeeze
        sq = float(state.get("initiator_squeeze_fraction", 0.0))
        self._init_bulb_scale.Set(Gf.Vec3f(1.0 - .44*sq, 1.0 + .16*sq, 1.0))

        # 3. Initiator spray droplets
        i_spray = state.get("initiator_spray", [])
        with Sdf.ChangeBlock():
            visible_spray = [s for s in i_spray if s.get("age", -1.0) >= 0.0]
            if visible_spray:
                pos, ori, scl = [], [], []
                for s in visible_spray:
                    pos.append(Gf.Vec3f(*map(float, s["pos"])))
                    ori.append(_quat_from_z_dir(s["vx"], s["vy"], s["vz"]))
                    r = float(s["r"])
                    scl.append(Gf.Vec3f(r, r, r * 1.65))
                self.init_inst.CreateProtoIndicesAttr([0] * len(pos))
                self.init_inst.CreatePositionsAttr(pos)
                self.init_inst.CreateOrientationsAttr(ori)
                self.init_inst.CreateScalesAttr(scl)
            else:
                self.init_inst.CreateProtoIndicesAttr([])
                self.init_inst.CreatePositionsAttr([])
                self.init_inst.CreateOrientationsAttr([])
                self.init_inst.CreateScalesAttr([])

        # 4. Siphon liquid column
        siphon_prog = float(state.get("siphon_progress", 0.0))
        t_f = float(state.get("fountain_time_s", 0.0))
        if siphon_prog > 0.01:
            self._set_vis(self.siphon_mesh.GetPrim(), True)
            s_max = max(0.015, siphon_prog * self.siphon_len)
            s_vals = np.r_[0.,np.linspace(.0006,s_max-.0006,38),s_max]
            c_pts = np.column_stack([
                np.interp(s_vals, self.siphon_arc, self.siphon_pts[:, 0]),
                np.interp(s_vals, self.siphon_arc, self.siphon_pts[:, 1]),
                np.interp(s_vals, self.siphon_arc, self.siphon_pts[:, 2]),
            ])
            bore = np.interp(s_vals,[self.siphon_len-.028,self.siphon_len],[.0021,.00085])
            rads = np.minimum(.00179,bore-.00012)
            s_pts, _, s_norms = build_swept_tube_geom(c_pts, rads, n_u=16)
            with Sdf.ChangeBlock():
                self.siphon_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in s_pts]))
                self.siphon_mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in s_norms]))
        else:
            self._set_vis(self.siphon_mesh.GetPrim(), False)

        # 5. Crystal-clear FlaskPoolLiquid with central plunge aeration
        flask_ml = float(state.get("flask_ml", 0.0))
        jet_power = float(state.get("jet_power", 0.0))
        z_pool = flask_z_from_ml(flask_ml)
        landing = min(1., float(state.get("return_flow_ml_s", 0.)) / 9.)
        wall_return = landing * max(0., state["cascade_sweep"] - state["drain_sweep"])
        if flask_ml > .70:
            self._set_vis(self.pool_mesh.GetPrim(), True)
            p_pts, p_faces, p_norms = build_flask_pool_geom(z_pool, landing, t_f, wall_return)
            aer = .62 * landing if flask_ml > 5.0 else 0.0
            with Sdf.ChangeBlock():
                if len(self.pool_mesh.GetPointsAttr().Get()) != len(p_pts):
                    _apply_mesh(self.pool_mesh, p_pts, p_faces, p_norms)
                else:
                    self.pool_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p_pts.astype(np.float32)))
                    self.pool_mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(p_norms.astype(np.float32)))
                self.sh_pool.GetInput("t_fountain").Set(t_f)
                self.sh_pool.GetInput("aeration_strength").Set(float(aer))
        else:
            self._set_vis(self.pool_mesh.GetPrim(), False)

        # Jet and splash follow the measured fountain state.
        z_apex = float(state.get("jet_apex_z", NOZZLE_TIP_Z))
        dome_impact = float(state.get("dome_impact", 0.0))
        nozzle = np.asarray(state.get("nozzle_tip", [0., 0., NOZZLE_TIP_Z]))
        z_start = nozzle[2] - .0002
        if jet_power > .01 and z_apex > z_start + .0015 and z_pool < nozzle[2]:
            self._set_vis(self.jet_mesh.GetPrim(), True)
            j_pts, _, j_norms = build_fountain_jet_geom(z_apex, state["jet_speed_mps"], t_f, z_start=z_start)
            falloff = np.clip((z_apex - j_pts[:, 2]) / (z_apex - z_start), 0, 1)
            j_pts[:, :2] += falloff[:, None] * nozzle[:2]
            with Sdf.ChangeBlock():
                self.jet_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in j_pts]))
                self.jet_mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in j_norms]))

        else:
            self._set_vis(self.jet_mesh.GetPrim(), False)

        if "jet_time_s" in state and state["jet_time_s"] > 0.:
            self._splash(state["jet_time_s"], z_pool, z_apex, dome_impact,
                         state["cascade_sweep"], state["drain_sweep"], jet_power,
                         state["jet_rise_s"], nozzle, landing)

        # 10. FountainBubbles fine rising micro-bubbles inside clear pool
        with Sdf.ChangeBlock():
            if flask_ml > 10.0 and jet_power > 0.06:
                n_b = int(self._n_bubbles * min(1.0, 0.25 + 0.95 * jet_power))
                pos, ori, scl = [], [], []
                z_lo = max(FLASK_Z_BOTTOM + 0.005, z_pool - 0.048)
                span = max(0.004, z_pool - 0.0015 - z_lo)
                for i in range(n_b):
                    u = (self._bb_phase[i] + t_f * (self._bb_speed[i] / span)) % 1.0
                    pz = z_lo + u * span
                    rmax = max(0.003, flask_r_at_z(pz) - 0.0022)
                    rr = min(rmax, self._bb_r[i] * (0.28 + 0.72 * (u ** 0.75)))
                    phi = self._bb_phi[i] + 2.2 * t_f * (1.0 - 0.45 * u)
                    px, py = rr * math.cos(phi), rr * math.sin(phi)
                    pos.append(Gf.Vec3f(px, py, pz))
                    ori.append(Gf.Quath(1.0, 0.0, 0.0, 0.0))
                    br = float(self._bb_rad[i]) * (0.85 + 0.3 * u)
                    scl.append(Gf.Vec3f(br, br, br))
                self.bubble_inst.CreateProtoIndicesAttr([0] * len(pos))
                self.bubble_inst.CreatePositionsAttr(pos)
                self.bubble_inst.CreateOrientationsAttr(ori)
                self.bubble_inst.CreateScalesAttr(scl)
            else:
                self.bubble_inst.CreateProtoIndicesAttr([])
                self.bubble_inst.CreatePositionsAttr([])
                self.bubble_inst.CreateOrientationsAttr([])
                self.bubble_inst.CreateScalesAttr([])
