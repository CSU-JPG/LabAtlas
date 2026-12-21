"""Coupled volumetric pouring, solid dissolution, and two-color luminol chemiluminescence VFX."""
import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .paths import (BACKDROP, FORMALIN, LUMINOL_VIAL, PEROXIDE, PREP, PROCESS,
                    REACTION_LIGHTS, REACTOR, REACTOR_LIP_M, STIRRER, STIR_BAR, WATER)

# Calibrated inner cavity geometry (m, local vessel frame)
REACTOR_R_INNER = 0.06260
REACTOR_Z_FLOOR = .005
FOAM_RADIUS = REACTOR_R_INNER - 0.00105

def _liquid_cavity(radius, floor, rim, sides=56):
    a = np.arange(sides) * math.tau / sides
    xy = radius * np.column_stack([np.cos(a), np.sin(a)])
    cavity = np.column_stack([np.tile(xy, (2, 1)), np.repeat([floor, rim], sides)])
    i = np.arange(sides)
    j = (i + 1) % sides
    edges = np.concatenate((np.column_stack([i, j]), np.column_stack([i + sides, j + sides]),
                            np.column_stack([i, i + sides])))
    return cavity, edges


_PREP_CAVITY = _liquid_cavity(.0226, .0034, .068)
_CYLINDER_CAVITY = _liquid_cavity(.0104, .00815, .1886)


def _sstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _apply_mesh(mesh, pts, faces, fv_norms, *, replace_topology=False):
    with Sdf.ChangeBlock():
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(fv_norms, dtype=np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if replace_topology or not mesh.GetFaceVertexCountsAttr().HasAuthoredValue():
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, dtype=np.float32)))
        mesh.CreateExtentAttr([
            Gf.Vec3f(*map(float, pts.min(axis=0))),
            Gf.Vec3f(*map(float, pts.max(axis=0))),
        ])


def build_cylinder_liquid_geom(radius, floor_z, max_h, vol_ml, up_local=(0., 0., 1.),
                               nu=48, nr=6, vortex_depth=0.0):
    """Closed upright or gravity-tilted cylindrical liquid volume."""
    r = radius - 0.00025
    height = max(0.0012, (vol_ml * 1e-6) / (math.pi * r * r))
    up = np.asarray(up_local, dtype=float)
    up /= max(1e-9, np.linalg.norm(up))
    tilt_x = math.atan2(-up[0], max(1e-4, up[2]))
    tilt_y = math.atan2(-up[1], max(1e-4, up[2]))
    sx, sy = math.tan(np.clip(tilt_x, -1.5, 1.5)), math.tan(np.clip(tilt_y, -1.5, 1.5))
    z0 = float(floor_z) + 0.0002
    z1 = z0 + height

    def top_z(x, y):
        rr = math.hypot(x, y)
        men = 0.00038 * (rr / max(1e-6, r)) ** 2.4
        vortex = -vortex_depth * math.exp(-((rr / max(1e-6, 0.42 * r)) ** 2))
        return float(np.clip(z1 + sx * x + sy * y + men + vortex, z0 + 0.0005, z0 + max_h))

    pts, faces = [np.array([0.0, 0.0, z0])], []
    for is_top in (False, True):
        for iu in range(nu):
            a = math.tau * iu / nu
            xx, yy = r * math.cos(a), r * math.sin(a)
            pts.append(np.array([xx, yy, top_z(xx, yy) if is_top else z0]))
    for ir in range(nr - 1, 0, -1):
        rr = r * (ir / nr)
        for iu in range(nu):
            a = math.tau * iu / nu
            xx, yy = rr * math.cos(a), rr * math.sin(a)
            pts.append(np.array([xx, yy, top_z(xx, yy)]))
    pts.append(np.array([0.0, 0.0, top_z(0.0, 0.0)]))
    pts = np.asarray(pts)

    for iu in range(nu):
        faces.append([0, 1 + (iu + 1) % nu, 1 + iu])
    n_rings = 2 + (nr - 1)
    for ir in range(n_rings - 1):
        r0, r1 = 1 + ir * nu, 1 + (ir + 1) * nu
        for iu in range(nu):
            j = (iu + 1) % nu
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_rings - 1) * nu
    tc = len(pts) - 1
    for iu in range(nu):
        faces.append([top_r + iu, top_r + (iu + 1) % nu, tc])

    v_nrm = np.zeros_like(pts)
    for f in faces:
        fn = np.cross(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]])
        for vid in f:
            v_nrm[vid] += fn
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))
    fv = [v_nrm[vid] for f in faces for vid in f]
    return pts, faces, fv


def build_beaker_liquid_geom(volume_ml, up_local, *, cylinder=False):
    """Build a closed liquid volume by clipping the measured bore in the gravity frame."""
    cavity, cavity_edges = _CYLINDER_CAVITY if cylinder else _PREP_CAVITY
    up = np.asarray(up_local, dtype=float)
    up /= max(1e-9, np.linalg.norm(up))
    heights = cavity @ up
    bottom, rim = float(heights.min()), float(heights.max())
    target_m3 = max(0.05, float(volume_ml)) * 1e-6

    def clipped(level):
        inside = heights <= level
        edges = cavity_edges[inside[cavity_edges[:, 0]] != inside[cavity_edges[:, 1]]]
        s, e = edges.T
        alpha = (level - heights[s]) / (heights[e] - heights[s])
        cross = cavity[s] + alpha[:, None] * (cavity[e] - cavity[s])
        return ConvexHull(np.concatenate([cavity[inside], cross]))

    def err(level):
        return -target_m3 if level <= bottom else clipped(level).volume - target_m3

    if err(rim - 1e-4) <= 0:
        level = rim - 1e-4
    else:
        level = brentq(err, bottom, rim - 1e-4, xtol=1e-10)
    hull = clipped(level)
    pts = hull.points
    faces = hull.simplices.copy()
    tri = pts[faces]
    w = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (w * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    normals = np.repeat(hull.equations[:, None, :3], 3, axis=1)
    wall = (np.abs(hull.equations[:, 2]) < 1e-8) & ((hull.equations[:, :3] @ up) < 1 - 1e-8)
    radial = pts[faces[wall]].copy()
    radial[..., 2] = 0.0
    normals[wall] = radial / np.maximum(1e-9, np.linalg.norm(radial, axis=2, keepdims=True))
    return pts, faces, normals.reshape(-1, 3)


def ripple_offsets(xy, faces, radius, ripples, now):
    displacement = np.zeros(len(xy))
    if not ripples:
        return displacement
    for t0, x, y, amplitude in ripples:
        age = now - t0
        if 0.0 <= age < 1.8:
            distance = np.linalg.norm(xy - (x, y), axis=1)
            envelope = (1. - math.exp(-age / .04)) * math.exp(-age / .55) * (1. - (age / 1.8)**4)
            packet = np.exp(-((distance - .19 * age) / .022)**2)
            displacement += amplitude * envelope * packet * np.cos(math.tau * (distance - .19 * age) / .028)
    edge = np.maximum(0., 1. - (np.linalg.norm(xy, axis=1) / radius)**3)
    displacement *= edge
    if not np.any(displacement):
        return displacement

    triangles = np.array([tri for face in faces for tri in
                          ([face[:3], [face[0], face[2], face[3]]] if len(face) == 4 else [face])])
    a, b, c = xy[triangles].transpose(1, 0, 2)
    u, v = b - a, c - a
    areas = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    displacement -= edge * (areas @ displacement[triangles].sum(axis=1)) / (areas @ edge[triangles].sum(axis=1))
    return displacement * min(1., .0012 / max(1.e-9, np.max(np.abs(displacement))))


# Measurements of the task-local glass cavity after the USD transforms.
_HEEL_Z = np.array([.0050, .0059, .0074, .0100, REACTOR_LIP_M])
_HEEL_R = np.array([.0588, .06031, .06152, REACTOR_R_INNER, REACTOR_R_INNER]) - 0.00010
_LIQUID_BOTTOM = _HEEL_Z[0] + 0.00004


def reactor_level(vol_ml):
    """Solve the fill height from the piecewise-conical interior."""
    height = _LIQUID_BOTTOM
    radius = np.interp(height, _HEEL_Z, _HEEL_R)
    volume = max(0., vol_ml) * 1.e-6
    for upper, outer in zip(_HEEL_Z[1:], _HEEL_R[1:]):
        slope = (outer - radius) / (upper - height)

        def fill(depth):
            return math.pi * depth * (radius**2 + depth * slope * (radius + depth * slope / 3.))

        depth = upper - height
        capacity = fill(depth)
        if volume <= capacity:
            return height + brentq(lambda value: fill(value) - volume, 0., depth)
        height, radius = upper, outer
        volume -= capacity
    return height


def build_reactor_liquid_geom(vol_ml, ripples=(), now=0.0):
    """A closed liquid body fitted to the heel with a wetting meniscus."""
    level = max(_LIQUID_BOTTOM + 0.00015, reactor_level(vol_ml))
    z0 = _LIQUID_BOTTOM
    wall_z = np.linspace(z0, level + 0.00033, 10)
    wall_r = np.interp(wall_z, _HEEL_Z, _HEEL_R)
    inner_r = wall_r[-1]
    top_r = inner_r * np.array([0.994, 0.982, 0.956, 0.88, 0.72, 0.52, 0.29, 0.11])
    top_z = level + 0.00033 * np.exp((top_r - inner_r) / 0.00072)
    radial = np.r_[wall_r, top_r]
    height = np.r_[wall_z, top_z]
    count = 112
    angles = np.arange(count) * (math.tau / count)
    xy = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.vstack((
        [0., 0., z0],
        np.column_stack(((radial[:, None, None] * xy).reshape(-1, 2), np.repeat(height, count))),
        [0., 0., level],
    ))
    faces = [[0, 1 + (i + 1) % count, 1 + i] for i in range(count)]
    for ring in range(len(radial) - 1):
        a = 1 + ring * count
        b = a + count
        faces.extend([a+i, a+(i+1)%count, b+(i+1)%count, b+i] for i in range(count))
    outer = 1 + (len(radial) - 1) * count
    faces.extend([outer+i, outer+(i+1)%count, len(points)-1] for i in range(count))
    top_start = 1 + (len(wall_z) - 1) * count
    i_start = count * len(wall_z)
    points[top_start:, 2] += ripple_offsets(
        points[top_start:, :2], [np.asarray(face) - top_start for face in faces[i_start:]],
        inner_r, ripples, now,
    )
    p0, p1, p2 = points[np.asarray([face[:3] for face in faces])].transpose(1, 0, 2)
    normals = np.cross(p1-p0, p2-p0)
    vertices = np.concatenate(faces)
    smooth = np.zeros_like(points)
    np.add.at(smooth, vertices, np.repeat(normals, [len(face) for face in faces], axis=0))
    smooth /= np.maximum(1.e-12, np.linalg.norm(smooth, axis=1, keepdims=True))
    per_corner = smooth[vertices]
    per_corner[:3*count] = [0., 0., -1.]
    return points, faces, per_corner


def foam_surface_height(radius, theta, height, t):
    """A shallow foam surface that climbs slightly where it wets the glass."""
    fraction = np.minimum(1., radius / FOAM_RADIUS)
    wall_rise = min(.0025, .034 * height) * fraction**5
    edge_rounding = min(.0004, .010 * height) * fraction**16
    texture = (
        .00060 * np.sin(11. * theta - 1.6 * t + 13. * fraction) * fraction
        + .00037 * np.cos(17. * theta + 1.9 * t - 7. * fraction) * fraction**2
        + .00028 * np.sin(17. * fraction - 1.4 * t) * (1. - .37 * fraction)
    )
    return height - min(.0025, .034 * height) + wall_rise - edge_rounding + min(1., height / .018) * texture


def build_foam_column_geom(z_base, foam_height, t_react):
    """Closed foam volume with an irregular, nearly flat top."""
    nu, nv, top_rings = 96, 18, 10
    h = max(.00012, float(foam_height))
    pts = [[0., 0., z_base]]
    a = np.arange(nu) * (math.tau / nu)
    cos_a, sin_a = np.cos(a), np.sin(a)
    perimeter = foam_surface_height(FOAM_RADIUS, a, h, t_react)

    for v in np.linspace(0., 1., nv + 1):
        r = FOAM_RADIUS + .00013 * np.sin(6. * a + 1.4 * t_react) * v
        pts.extend(np.column_stack((r * cos_a, r * sin_a, z_base + perimeter * v)))

    for ring in range(1, top_rings):
        r = FOAM_RADIUS * math.cos(ring * math.pi / (2. * top_rings))
        z = z_base + foam_surface_height(r, a, h, t_react)
        pts.extend(np.column_stack((r * cos_a, r * sin_a, z)))

    pts.append([0., 0., z_base + foam_surface_height(0., 0., h, t_react)])
    pts = np.asarray(pts)

    n_rings = (nv + 1) + (top_rings - 1)
    faces = []
    for iu in range(nu):
        faces.append([0, 1 + (iu + 1) % nu, 1 + iu])
    for ir in range(n_rings - 1):
        r0, r1 = 1 + ir * nu, 1 + (ir + 1) * nu
        for iu in range(nu):
            j = (iu + 1) % nu
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_rings - 1) * nu
    tc = len(pts) - 1
    for iu in range(nu):
        faces.append([top_r + iu, top_r + (iu + 1) % nu, tc])

    p0, p1, p2 = pts[np.asarray([face[:3] for face in faces])].transpose(1, 0, 2)
    face_normals = np.cross(p1 - p0, p2 - p0)
    vertices = np.concatenate(faces)
    v_nrm = np.zeros_like(pts)
    np.add.at(v_nrm, vertices, np.repeat(face_normals, [len(face) for face in faces], axis=0))
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))
    fv = v_nrm[vertices]
    return pts, faces, fv


def build_stream_geom(p0, v0, target_z, n_seg=16, nu=12, radius=0.0022):
    """Closed parabolic refractive stream tube from spout p0 to target_z."""
    g = 9.81
    vz = float(v0[2])
    dz = max(0.004, float(p0[2] - target_z))
    t_end = (vz + math.sqrt(vz * vz + 2.0 * g * dz)) / g
    ts = np.linspace(0.0, t_end, n_seg)
    centers = np.array([
        p0 + v0 * t + np.array([0.0, 0.0, -0.5 * g * t * t])
        for t in ts
    ])
    tangents = np.array([v0 + np.array([0.0, 0.0, -g * t]) for t in ts])
    tangents /= np.maximum(1e-9, np.linalg.norm(tangents, axis=1, keepdims=True))
    pts = [centers[0] - tangents[0] * 0.001]
    for idx, (c, tan) in enumerate(zip(centers, tangents)):
        ref = np.array([0., 1., 0.]) if abs(tan[1]) < 0.9 else np.array([1., 0., 0.])
        u_ax = np.cross(tan, ref); u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(tan, u_ax)
        rr = radius * (1.0 - 0.27 * idx / (n_seg - 1))
        for iu in range(nu):
            a = math.tau * iu / nu
            pts.append(c + rr * (math.cos(a) * u_ax + math.sin(a) * v_ax))
    pts.append(centers[-1] + tangents[-1] * 0.001)
    pts = np.asarray(pts)
    faces = []
    for iu in range(nu):
        faces.append([0, 1 + (iu + 1) % nu, 1 + iu])
    for ir in range(n_seg - 1):
        r0, r1 = 1 + ir * nu, 1 + (ir + 1) * nu
        for iu in range(nu):
            j = (iu + 1) % nu
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_seg - 1) * nu
    tc = len(pts) - 1
    for iu in range(nu):
        faces.append([top_r + iu, top_r + (iu + 1) % nu, tc])
    v_nrm = np.zeros_like(pts)
    for f in faces:
        fn = np.cross(pts[f[1]] - pts[f[0]], pts[f[2]] - pts[f[0]])
        for vid in f:
            v_nrm[vid] += fn
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))
    return pts, faces, [v_nrm[vid] for f in faces for vid in f]


class ReactionVisuals:
    def __init__(self, stage, cfg):
        self.stage = stage
        self.cfg = cfg
        self.o = np.asarray(cfg["environment"]["workspace_origin_m"], dtype=float)
        self.shaders = {
            "prep": UsdShade.Shader.Get(stage, PROCESS + "/Materials/PrepLiquid/Shader"),
            "stream": UsdShade.Shader.Get(stage, PROCESS + "/Materials/StreamLiquid/Shader"),
            "reactor": UsdShade.Shader.Get(stage, PROCESS + "/Materials/LuminolChemi/Shader"),
            "foam": UsdShade.Shader.Get(stage, PROCESS + "/Materials/LuminolFoam/Shader"),
            "bubble": UsdShade.Shader.Get(stage, PROCESS + "/Materials/LuminolBubble/Shader"),
            "mist": UsdShade.Shader.Get(stage, PROCESS + "/Materials/FoamMist/Shader"),
            "stir_led": UsdShade.Shader.Get(stage, STIRRER + "/StirrerLEDMat/Shader"),
        }
        self.meshes = {
            "vial": UsdGeom.Mesh.Get(stage, LUMINOL_VIAL + "/TaskLiquid"),
            "prep": UsdGeom.Mesh.Get(stage, PREP + "/TaskLiquid"),
            "water": UsdGeom.Mesh.Get(stage, WATER + "/TaskLiquid"),
            "formalin": UsdGeom.Mesh.Get(stage, FORMALIN + "/TaskLiquid"),
            "peroxide": UsdGeom.Mesh.Get(stage, PEROXIDE + "/TaskLiquid"),
            "reactor": UsdGeom.Mesh.Get(stage, REACTOR + "/TaskLiquid"),
            "foam": UsdGeom.Mesh.Get(stage, REACTOR + "/FoamColumn"),
            "mist": UsdGeom.Mesh.Get(stage, REACTOR + "/FoamMist"),
            "stream": UsdGeom.Mesh.Get(stage, PROCESS + "/PourStream"),
        }
        self.insts = {
            "vial_solids": UsdGeom.PointInstancer.Get(stage, LUMINOL_VIAL + "/SolidBed"),
            "prep_solids": UsdGeom.PointInstancer.Get(stage, PREP + "/SolidBed"),
            "prep_lum": UsdGeom.PointInstancer.Get(stage, PREP + "/LuminolBed"),
            "bubbles": UsdGeom.PointInstancer.Get(stage, REACTOR + "/FoamBubbles"),
            "lum_fly": UsdGeom.PointInstancer.Get(stage, PROCESS + "/LuminolFlight"),
        }
        self.stir_bar = UsdGeom.Xformable(stage.GetPrimAtPath(STIR_BAR))
        self.core_light = UsdLux.SphereLight.Get(stage, REACTION_LIGHTS + "/CoreGlow")
        self.rim_light = UsdLux.SphereLight.Get(stage, REACTION_LIGHTS + "/WallRimGlow")

        # Precompute deterministic positions and radii for the bubbles.
        rng = np.random.default_rng(108)
        self.n_wall = 1800
        self.n_surface = 900
        self.n_rise = 1440
        self.n_spray = 160
        self.wall_theta = rng.uniform(0.0, math.tau, self.n_wall)
        self.wall_z_frac = rng.beta(1.05, 1.35, self.n_wall)
        self.wall_speed = rng.uniform(0.04, 0.14, self.n_wall)
        self.wall_size = np.where(
            rng.uniform(0, 1, self.n_wall) < 0.18,
            rng.uniform(0.0010, 0.00160, self.n_wall),
            np.where(rng.uniform(0, 1, self.n_wall) < 0.55,
                     rng.uniform(0.00060, 0.00115, self.n_wall),
                     rng.uniform(0.00035, 0.00075, self.n_wall)),
        )
        self.surface_r = (REACTOR_R_INNER - 0.0015) * np.sqrt(rng.uniform(0.01, 0.98, self.n_surface))
        self.surface_th = rng.uniform(0.0, math.tau, self.n_surface)
        self.surface_size = rng.uniform(0.00048, 0.00150, self.n_surface)
        self.rise_r = np.where(
            rng.random(self.n_rise) < .58,
            rng.uniform(.0570, .0613, self.n_rise),
            .0570 * np.sqrt(rng.random(self.n_rise)),
        )
        self.rise_th = rng.uniform(0.0, math.tau, self.n_rise)
        self.rise_phase = rng.random(self.n_rise)
        self.rise_rate = rng.uniform(.27, .65, self.n_rise)
        self.rise_size = rng.uniform(.00022, .00072, self.n_rise)
        self.spray_rad = .057 * np.sqrt(rng.random(self.n_spray))
        self.spray_angle = rng.uniform(0., math.tau, self.n_spray)
        self.spray_phase = rng.random(self.n_spray)
        self.spray_height = rng.uniform(.006, .026, self.n_spray)
        self.spray_size = rng.uniform(.00013, .00038, self.n_spray)
        self.mist_points = np.asarray(self.meshes["mist"].GetPointsAttr().Get(), dtype=np.float32)

        # Prep solid initial geometry cache
        self._prep_base_pos = np.asarray(self.insts["prep_solids"].GetPositionsAttr().Get(), dtype=float)
        self._prep_base_scl = np.asarray(self.insts["prep_solids"].GetScalesAttr().Get(), dtype=float)
        self._lum_base_pos = np.asarray(self.insts["prep_lum"].GetPositionsAttr().Get(), dtype=float)
        self._lum_base_scl = np.asarray(self.insts["prep_lum"].GetScalesAttr().Get(), dtype=float)

    def set_view_lighting(self, meta, state=None, *, closeup_elapsed_s=0.0):
        """Set the house lights for the wide views, or the close-up lighting pass."""
        level, fill, late_fill, blackout, pour_rim = 1.0, 0.0, 0.0, 0.0, 0.0
        if state is not None:
            t = state["t_react"]
            fade = float(self.cfg["process"]["reaction_observe_s"])
            late_fill = _sstep(fade - 4.0, fade - 0.5, t)
            blackout = _sstep(.04, .58, closeup_elapsed_s)
            pour_rim = blackout * (1. - _sstep(3.15, 5.15, t))
            level = .62 * (1. - blackout) + .90 * late_fill
            fill = .76 * (1. - blackout) + .012 * blackout + .55 * late_fill
        with Sdf.ChangeBlock():
            # The wider dark screen fills the close-up without covering the workcell views.
            hidden = "invisible" if state is not None else "inherited"
            for path in (BACKDROP, STIRRER, PREP, LUMINOL_VIAL, WATER, FORMALIN):
                UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).GetVisibilityAttr().Set(hidden)
            UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/CloseupBackdrop")).GetVisibilityAttr().Set(
                "inherited" if state is not None else "invisible")
            for path, base in meta["lab_lights"].items():
                UsdLux.LightAPI(self.stage.GetPrimAtPath(path)).GetIntensityAttr().Set(base * level)
            for name, (path, base) in meta["closeup_lights"].items():
                if name == "bench":
                    light_scale = late_fill
                elif name == "edge":
                    light_scale = fill
                elif name == "pour_rim":
                    light_scale = pour_rim
                elif name.startswith("outline_"):
                    light_scale = blackout * (1. - late_fill)
                else:
                    light_scale = fill * (1. - .70 * blackout * (1. - late_fill))
                UsdLux.LightAPI(self.stage.GetPrimAtPath(path)).GetIntensityAttr().Set(base * light_scale)
            n_emit = UsdShade.Shader.Get(self.stage, "/World/Laboratory/BaseInfrastructure/_materials/N_emitter/Principled_BSDF")
            if n_emit:
                inp = n_emit.GetInput("emissiveColor")
                if inp:
                    inp.Set(Gf.Vec3f(3.0 * level, 2.91 * level, 2.70 * level))

    def sync(self, state, meta, body_rotations):
        """Push exact chemical & visual state to USD meshes, MDL shaders, and lights."""

        # Stirrer LED & StirBar
        led_sh = self.shaders.get("stir_led")
        if led_sh:
            if state["stir_on"]:
                led_sh.GetInput("emissive_color").Set(Gf.Vec3f(0.10, 1.00, 0.30))
                led_sh.GetInput("emissive_intensity").Set(45.0)
            else:
                led_sh.GetInput("emissive_color").Set(Gf.Vec3f(0.05, 0.15, 0.05))
                led_sh.GetInput("emissive_intensity").Set(0.0)
        if self.stir_bar:
            ops = self.stir_bar.GetOrderedXformOps()
            if len(ops) == 1:
                self.stir_bar.AddRotateZOp().Set(math.degrees(state["stir_angle"]))
            else:
                ops[1].Set(math.degrees(state["stir_angle"]))

        # Source cylinders & vial
        for key, path, args in [
            ("water", WATER, (0.0105, 0.0080, 0.165)),
            ("formalin", FORMALIN, (0.0105, 0.0080, 0.165)),
            ("peroxide", PEROXIDE, (0.0105, 0.0080, 0.165)),
        ]:
            vol = state[f"{key}_ml"]
            mesh = self.meshes[key]
            if vol <= 0.05:
                mesh.GetVisibilityAttr().Set("invisible")
            else:
                mesh.GetVisibilityAttr().Set("inherited")
                rot = body_rotations.get(path, np.eye(3))
                up_local = rot.T @ np.array([0., 0., 1.])
                if up_local[2] > .985:
                    pts, fac, nrm = build_cylinder_liquid_geom(*args, vol, up_local=up_local)
                else:
                    pts, fac, nrm = build_beaker_liquid_geom(vol, up_local, cylinder=True)
                _apply_mesh(mesh, pts, fac, nrm, replace_topology=True)

        # Luminol vial solids
        lum_rem = 1.0 - state["luminol_poured_frac"]
        if lum_rem <= 0.05:
            self.insts["vial_solids"].GetVisibilityAttr().Set("invisible")
        else:
            self.insts["vial_solids"].GetVisibilityAttr().Set("inherited")

        # PrepBeaker solids + liquid color darkening
        diss = float(np.clip(state["dissolved_fraction"], 0.0, 1.0))
        if diss >= 0.995:
            self.insts["prep_solids"].GetVisibilityAttr().Set("invisible")
            self.insts["prep_lum"].GetVisibilityAttr().Set("invisible")
        else:
            s_scale = max(0.05, (1.0 - diss) ** 0.45)
            self.insts["prep_solids"].GetVisibilityAttr().Set("inherited")
            self.insts["prep_solids"].GetPositionsAttr().Set(Vt.Vec3fArray([
                Gf.Vec3f(float(p[0] * (0.65 + 0.35 * s_scale)),
                         float(p[1] * (0.65 + 0.35 * s_scale)),
                         float(0.0036 + (p[2] - 0.0036) * s_scale))
                for p in self._prep_base_pos
            ]))
            self.insts["prep_solids"].GetScalesAttr().Set(Vt.Vec3fArray([
                Gf.Vec3f(float(s[0] * s_scale), float(s[1] * s_scale), float(s[2] * s_scale))
                for s in self._prep_base_scl
            ]))
            if state["luminol_added_frac"] > 0.05:
                self.insts["prep_lum"].GetVisibilityAttr().Set("inherited")
                self.insts["prep_lum"].GetScalesAttr().Set(Vt.Vec3fArray([
                    Gf.Vec3f(float(s[0] * s_scale), float(s[1] * s_scale), float(s[2] * s_scale))
                    for s in self._lum_base_scl
                ]))
            else:
                self.insts["prep_lum"].GetVisibilityAttr().Set("invisible")

        prep_ml = state["prep_ml"]
        pm = self.meshes["prep"]
        if prep_ml <= 0.1:
            pm.GetVisibilityAttr().Set("invisible")
        else:
            pm.GetVisibilityAttr().Set("inherited")
            rot = body_rotations.get(PREP, np.eye(3))
            up_local = rot.T @ np.array([0., 0., 1.])
            if up_local[2] > 0.985:
                v_dip = 0.0042 if state["stir_on"] else 0.0
                pts, fac, nrm = build_cylinder_liquid_geom(0.0226, 0.0034, 0.068, prep_ml,
                                                           up_local=up_local, nu=64, nr=8, vortex_depth=v_dip)
                _apply_mesh(pm, pts, fac, nrm, replace_topology=True)
            else:
                pts, fac, nrm = build_beaker_liquid_geom(prep_ml, up_local)
                _apply_mesh(pm, pts, fac, nrm, replace_topology=True)
            # Color transition: bright golden-yellow (diss=0) -> rich reddish-amber (0.5) -> deep espresso (1.0)
            if diss < 0.5:
                u = diss / 0.5
                abs_col = (0.8 + 14.0 * u, 4.5 + 32.0 * u, 30.0 + 55.0 * u)
                sca_col = (0.35 - 0.15 * u, 0.22 - 0.12 * u, 0.04)
            else:
                u = (diss - 0.5) / 0.5
                wine = _sstep(.35, 1., u)
                abs_col = (14.8 + 156.0 * wine, 36.5 + 1035.0 * wine, 85.0 + 760.0 * wine)
                sca_col = (0.20 - 0.14 * u, 0.10 - 0.07 * u, 0.04)
            self.shaders["prep"].GetInput("volume_absorption").Set(Gf.Vec3f(*abs_col))
            self.shaders["prep"].GetInput("volume_scattering").Set(Gf.Vec3f(*sca_col))

        # Active pour stream / falling luminol crystals
        pour = state.get("active_pour")
        if pour and pour.get("kind") == "liquid":
            self.meshes["stream"].GetVisibilityAttr().Set("inherited")
            s_pts, s_fac, s_nrm = build_stream_geom(
                np.asarray(pour["p0"], dtype=float),
                np.asarray(pour["v0"], dtype=float),
                float(pour["target_z"]),
                radius=float(pour.get("radius", 0.0020)),
            )
            _apply_mesh(self.meshes["stream"], s_pts, s_fac, s_nrm)
            abs_c = pour.get("abs", (0.015, 0.012, 0.010))
            sca_c = pour.get("sca", (0.002, 0.002, 0.002))
            self.shaders["stream"].GetInput("volume_absorption").Set(Gf.Vec3f(*abs_c))
            self.shaders["stream"].GetInput("volume_scattering").Set(Gf.Vec3f(*sca_c))
        else:
            self.meshes["stream"].GetVisibilityAttr().Set("invisible")

        if pour and pour.get("kind") == "solids" and pour.get("particles"):
            self.insts["lum_fly"].GetVisibilityAttr().Set("inherited")
            pts_f = [Gf.Vec3f(*map(float, p)) for p in pour["particles"]]
            n_f = len(pts_f)
            self.insts["lum_fly"].CreatePositionsAttr(Vt.Vec3fArray(pts_f))
            self.insts["lum_fly"].CreateProtoIndicesAttr(Vt.IntArray([0] * n_f))
            self.insts["lum_fly"].CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1, 0, 0, 0)] * n_f))
            self.insts["lum_fly"].CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(0.0016, 0.0014, 0.0010)] * n_f))
        else:
            self.insts["lum_fly"].GetVisibilityAttr().Set("invisible")

        # ReactionBeaker2000 liquid + foam + bubbles + condensation + dynamic glow lights
        rx_ml = state["reactor_ml"]
        rm = self.meshes["reactor"]
        if rx_ml <= 0.1:
            rm.GetVisibilityAttr().Set("invisible")
            self.meshes["foam"].GetVisibilityAttr().Set("invisible")
            self.meshes["mist"].GetVisibilityAttr().Set("invisible")
            self.insts["bubbles"].GetVisibilityAttr().Set("invisible")
            self.core_light.GetIntensityAttr().Set(0.0)
            self.core_light.GetPrim().GetAttribute("visibility").Set("invisible")
            self.rim_light.GetIntensityAttr().Set(0.0)
            self.rim_light.GetPrim().GetAttribute("visibility").Set("invisible")
            return

        rm.GetVisibilityAttr().Set("inherited")
        r_pts, r_fac, r_nrm = build_reactor_liquid_geom(rx_ml, state.get("ripples", ()), state["sim_time"])
        _apply_mesh(rm, r_pts, r_fac, r_nrm)
        z_top = reactor_level(rx_ml)

        t_react = float(state["t_react"])
        red_i = float(state["red_intensity"])
        blue_i = float(state["blue_intensity"])
        sw = float(state["switch_progress"])
        dec = float(state["decay_shift"])
        p_stage = float(state["pool_stage"])
        foam_h = float(state["foam_height_m"])

        sh_r = self.shaders["reactor"]
        sh_r.GetInput("t_react").Set(t_react)
        sh_r.GetInput("red_intensity").Set(red_i)
        sh_r.GetInput("blue_intensity").Set(blue_i)
        sh_r.GetInput("switch_progress").Set(sw)
        sh_r.GetInput("decay_shift").Set(dec)
        sh_r.GetInput("pool_stage").Set(p_stage)
        initial = self.cfg["process"].get("reactor_initial_ml", 0.)
        sh_r.GetInput("precursor_fraction").Set(max(0., 1. - initial / rx_ml))
        sh_r.GetInput("liquid_top_z").Set(float(z_top))
        sh_r.GetInput("reaction_origin_xy").Set(Gf.Vec2f(*state.get("reaction_origin_xy", (0., 0.))))

        # Keep the foam above the liquid interface. Overlapping transmissive
        # surfaces caused a flash when the first millimetres of foam emerged.
        fm = self.meshes["foam"]
        foam_base = z_top + .00038
        if state["reaction_started"]:
            fm.GetVisibilityAttr().Set("inherited")
            f_pts, f_fac, f_nrm = build_foam_column_geom(foam_base, foam_h, t_react)
            _apply_mesh(fm, f_pts, f_fac, f_nrm)
            sh_f = self.shaders["foam"]
            sh_f.GetInput("t_react").Set(t_react)
            sh_f.GetInput("base_z_m").Set(float(foam_base))
            sh_f.GetInput("foam_height_m").Set(float(foam_h))
            sh_f.GetInput("blue_intensity").Set(blue_i)
            sh_f.GetInput("decay_shift").Set(dec)
        else:
            fm.GetVisibilityAttr().Set("invisible")

        mist = self.meshes["mist"]
        mist_strength = _sstep(.001, .025, foam_h) * _sstep(.20, 1.1, blue_i)
        if mist_strength > 0.:
            mist.GetVisibilityAttr().Set("inherited")
            mist_base = foam_base + foam_h - .002
            pts = self.mist_points + np.array([0., 0., mist_base], dtype=np.float32)
            mist.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
            mist.GetExtentAttr().Set([Gf.Vec3f(*map(float, pts.min(axis=0))), Gf.Vec3f(*map(float, pts.max(axis=0)))])
            ms = self.shaders["mist"]
            ms.GetInput("t_react").Set(t_react)
            ms.GetInput("base_z_m").Set(float(mist_base))
            ms.GetInput("strength").Set(float(mist_strength))
            ms.GetInput("decay_shift").Set(dec)
        else:
            mist.GetVisibilityAttr().Set("invisible")

        # 3D bubbles (wall + surface + rising effervescence)
        b_inst = self.insts["bubbles"]
        transition_at = self.cfg["process"]["switch_start_s"]
        decay_at = self.cfg["process"]["decay_start_s"]
        if not state["reaction_started"] or (t_react < transition_at - 2.0 and foam_h <= 0.002):
            b_inst.GetVisibilityAttr().Set("invisible")
        else:
            b_inst.GetVisibilityAttr().Set("inherited")
            sh_b = self.shaders["bubble"]
            sh_b.GetInput("blue_intensity").Set(blue_i)
            sh_b.GetInput("red_intensity").Set(red_i * 0.035)
            sh_b.GetInput("decay_shift").Set(dec)

            b_pos, b_scl = [], []
            # Wall and surface bubbles scale with foam growth
            if foam_h > 0.0:
                z_base = foam_base
                n_w = int(self.n_wall * min(1.0, foam_h / 0.055))
                zf = (self.wall_z_frac[:n_w] + self.wall_speed[:n_w] * t_react) % 1.0
                th = self.wall_theta[:n_w] + 0.12 * np.sin(t_react + zf * 4.0)
                rr = REACTOR_R_INNER - .00016 - self.wall_size[:n_w]
                thickness = foam_surface_height(rr, th, foam_h, t_react)
                zz = z_base + .001 + zf * np.maximum(0., thickness - .002)
                for x, y, z, size in zip(rr * np.cos(th), rr * np.sin(th), zz, self.wall_size[:n_w]):
                    b_pos.append(Gf.Vec3f(float(x), float(y), float(z)))
                    b_scl.append(Gf.Vec3f(float(size)))

                n_s = int(self.n_surface * min(1.0, foam_h / .030))
                radius, angle, size = self.surface_r[:n_s], self.surface_th[:n_s], self.surface_size[:n_s]
                z = z_base + foam_surface_height(radius, angle, foam_h, t_react) - .52 * size
                for x, y, h, s in zip(radius * np.cos(angle), radius * np.sin(angle), z, size):
                    b_pos.append(Gf.Vec3f(float(x), float(y), float(h)))
                    b_scl.append(Gf.Vec3f(float(s)))

            # Bubbles grow from nuclei at the heel, rise through the wet foam and burst.
            fizz = _sstep(transition_at + 1.0, transition_at + 8.0, t_react) * (1.0 - _sstep(decay_at, decay_at + 13.0, t_react))
            if fizz > 0.:
                age = t_react - transition_at
                zf = (self.rise_phase + self.rise_rate * age) % 1.0
                zz = .006 + zf * (z_top - .006 + .58 * foam_h)
                th = self.rise_th + .040 * np.sin(3.6 * zf + 1.55 * age)
                birth = np.clip(zf / .09, 0., 1.)
                burst = np.clip((1. - zf) / .14, 0., 1.)
                size = self.rise_size * (0.58 + 0.64 * zf) * birth * burst * fizz
                for x, y, z, s in zip(self.rise_r * np.cos(th), self.rise_r * np.sin(th), zz, size):
                    b_pos.append(Gf.Vec3f(float(x), float(y), float(z)))
                    b_scl.append(Gf.Vec3f(float(s), float(s), float(1.16 * s)))
            if mist_strength > 0.:
                phase = (self.spray_phase + 0.68 * t_react) % 1.0
                theta = self.spray_angle + 0.20 * phase
                radius = self.spray_rad * (1. - .09 * phase)
                z_top_spray = foam_base + foam_surface_height(radius, theta, foam_h, t_react)
                height = z_top_spray + phase * self.spray_height
                sizes = self.spray_size * np.sin(math.pi * phase)**1.4 * mist_strength
                for x, y, z, s in zip(radius * np.cos(theta), radius * np.sin(theta), height, sizes):
                    b_pos.append(Gf.Vec3f(float(x), float(y), float(z)))
                    b_scl.append(Gf.Vec3f(float(s)))
            sh_b.GetInput("emissive_scale").Set(5.0 + 9.0 * fizz)

            if b_pos:
                n_b = len(b_pos)
                b_inst.CreatePositionsAttr(Vt.Vec3fArray(b_pos))
                b_inst.CreateProtoIndicesAttr(Vt.IntArray([0] * n_b))
                b_inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1, 0, 0, 0)] * n_b))
                b_inst.CreateScalesAttr(Vt.Vec3fArray(b_scl))
            else:
                b_inst.GetVisibilityAttr().Set("invisible")

        # Dynamic core & rim glow lights
        r_origin = self.o + self.cfg["layout"]["reactor_m"]
        red_col = np.array([1.0, 0.127, 0.200])
        cobalt_col = np.array([0.065, 0.115, 1.00])
        cyan_col = np.array([0.039, 0.37, 1.00])
        indigo_col = np.array([0.08, 0.14, 0.85])
        foam_colour = _sstep(.004, .040, foam_h)
        blue_live = (1.0 - foam_colour) * cobalt_col + foam_colour * cyan_col
        blue_col = (1.0 - dec) * blue_live + dec * indigo_col

        red_glow = red_i * (1.0 - _sstep(0.10, 0.91, sw))
        total_weight = max(1e-6, red_glow + blue_i)
        mix_col = (red_glow * red_col + blue_i * blue_col) / total_weight
        core_i = 128.0 * red_glow + (310.0 + 198.0 * foam_colour) * blue_i
        rim_i = 23.0 * red_glow + (67.0 + 53.0 * foam_colour) * blue_i
        mid_z = z_top - .0048 + .48 * foam_h
        core_offset = _sstep(0.0, 0.18, sw) * (1.0 - _sstep(0.28, 0.95, sw))
        core_ops = UsdGeom.Xformable(self.core_light).GetOrderedXformOps()
        core_ops[0].Set(Gf.Vec3d(*(r_origin + [0.052 * core_offset, 0.012 * core_offset, mid_z])))
        self.core_light.GetColorAttr().Set(Gf.Vec3f(*map(float, mix_col)))
        self.core_light.GetIntensityAttr().Set(float(core_i))
        self.core_light.GetPrim().GetAttribute("visibility").Set("inherited")

        rim_ops = UsdGeom.Xformable(self.rim_light).GetOrderedXformOps()
        rim_ops[0].Set(Gf.Vec3d(*(r_origin + [0.0, -0.095, 0.032 + 0.45 * foam_h])))
        self.rim_light.GetColorAttr().Set(Gf.Vec3f(*map(float, mix_col)))
        self.rim_light.GetIntensityAttr().Set(float(rim_i))
        self.rim_light.GetPrim().GetAttribute("visibility").Set("inherited")


def evaluate_reaction_kinetics(t_react, cfg):
    """Pure deterministic function mapping reaction elapsed time -> visual & judge parameters."""
    p = cfg["process"]
    t = max(0.0, float(t_react))
    switch_start, switch_end = p["switch_start_s"], p["switch_end_s"]
    peak, decay, end = p["blue_peak_s"], p["decay_start_s"], p["reaction_observe_s"]
    red_delay = float(p.get("red_delay_s", 9.8))
    red_rise = _sstep(red_delay, red_delay + 4.0, t)
    red_hold = 0.78 + 0.22 * _sstep(red_delay + 4., switch_start - 1., t)
    # The front displaces the red locally before the remaining red emission fades.
    red_i = red_rise * red_hold * (1.0 - _sstep(switch_end, switch_end + 3.4, t))
    sw = _sstep(switch_start, switch_end, t)

    blue_ign = 0.39 * _sstep(switch_start - 0.15, switch_start + 3.4, t)
    blue_ign += 0.30 * _sstep(switch_start + 2.0, switch_end + 2.0, t)
    blue_surge = 0.88 * _sstep(switch_end, peak + 0.8, t)
    blue_fade = 1.0 - 0.79 * _sstep(decay, decay + 10.0, t)
    blue_i = (blue_ign + blue_surge) * blue_fade * (1.0 - _sstep(decay + 13.0, end - 0.7, t))
    decay_shift = _sstep(decay + 1.0, decay + 19.0, t)

    growth = _sstep(switch_end - 2.0, peak, t)
    collapse = _sstep(decay + 0.3, decay + 15.5, t)
    foam_h = 0.062 * growth * (1.0 - collapse)
    pool_stage = _sstep(red_delay, red_delay + 4.2, t) + _sstep(decay + 9.0, end - 0.5, t)
    return {
        "t_react": t,
        "red_intensity": float(red_i),
        "blue_intensity": float(blue_i),
        "switch_progress": float(sw),
        "decay_shift": float(decay_shift),
        "foam_height_m": float(foam_h),
        "pool_stage": float(pool_stage),
    }
