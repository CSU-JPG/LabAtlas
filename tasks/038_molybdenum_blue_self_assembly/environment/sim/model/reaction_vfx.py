"""Optical liquid meshes, MolybdenumLiquid.mdl plume kinetics, zinc beds, and H2 bubbles."""

import math
from itertools import count

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# Reaction tube internal dimensions (from test_tube_25x150mm)
TUBE_R_INNER = 0.01130
TUBE_Z_CENTER = 0.0125
TUBE_LEVEL_TABLE = np.array([
    [0.0012, 0.0],
    [0.004964, 0.447],
    [0.008728, 1.565],
    [0.012492, 3.019],
    [0.016256, 4.529],
    [0.023785, 7.549],
    [0.031313, 10.569],
    [0.038841, 13.589],
    [0.042605, 15.099],
    [0.050133, 18.119],
    [0.060, 22.0],
])


def tube_z_from_ml(vol_ml):
    return float(np.interp(vol_ml, TUBE_LEVEL_TABLE[:, 1], TUBE_LEVEL_TABLE[:, 0]))


def zinc_bed_slots(count):
    """Pack grain centers from the curved floor up with measured inner-wall clearance."""
    rng = np.random.default_rng(7)
    diameter = 0.0041 * (52.0 / count) ** (1.0 / 3.0)
    clearance = TUBE_R_INNER - 0.00235
    # Candidate grain contacts span the bowl instead of accumulating on its axis.
    grid = np.arange(-8, 9) * diameter / 3
    xy = np.array([(x, y) for x in grid for y in grid if math.hypot(x, y) < clearance - 0.00022])
    xy += rng.uniform(-0.00010, 0.00010, xy.shape)
    floor = TUBE_Z_CENTER - np.sqrt(clearance ** 2 - np.sum(xy ** 2, axis=1))
    height = floor + rng.uniform(0.0, 0.00012, len(floor))
    slots = []
    for _ in range(count):
        slot = int(np.argmin(height))
        x, y = xy[slot]
        z = height[slot]
        slots.append((x, y, z))
        distance_sq = np.sum((xy - xy[slot]) ** 2, axis=1)
        nearby = distance_sq < diameter ** 2
        height[nearby] = np.maximum(height[nearby], z + np.sqrt(diameter ** 2 - distance_sq[nearby]))
    return np.asarray(slots)


def pellet_orientation(pellet):
    x, y, z, w = pellet["quat"]
    return Gf.Quath(float(w), float(x), float(y), float(z))


def ripple_offset(r, r_max, age, amplitude=0.00037):
    if age is None or age < 0.0 or age > 1.25:
        return 0.0
    rn = r / max(1e-6, r_max)
    env = math.exp(-3.0 * age) * math.sin(max(0.0, 1.0 - age / 1.25) * math.pi * 0.5)
    capillary = amplitude * env * math.cos(3.6 * math.pi * rn - 16.0 * age) * (1.0 - 0.48 * rn * rn)
    # Early Worthington impact crown & central jet rebound right after droplet landing
    crown = 0.0
    if age <= 0.32:
        c_env = math.exp(-age / 0.11) * math.sin(min(1.0, age / 0.055) * math.pi * 0.5)
        jet = 0.00105 * math.exp(-((rn / 0.24) ** 2))
        rim = 0.00072 * math.cos(2.3 * math.pi * rn) * (1.0 - 0.35 * rn * rn)
        crown = c_env * (jet + rim)
    return float(capillary + crown)


def build_tube_liquid_geom(z_top, ripple_age=None):
    nv, nu, nr = 24, 48, 8
    rc = TUBE_R_INNER - 0.00015
    z_top = max(TUBE_Z_CENTER - rc + 0.0015, float(z_top))
    pts, faces = [], []
    pts.append(np.array([0.0, 0.0, TUBE_Z_CENTER - rc]))
    for iv in range(1, nv + 1):
        v = iv / nv
        if z_top >= TUBE_Z_CENTER:
            if v <= 0.35:
                th = (v / 0.35) * (math.pi * 0.5)
                rr, zz = rc * math.sin(th), TUBE_Z_CENTER - rc * math.cos(th)
            else:
                u = (v - 0.35) / 0.65
                rr, zz = rc, TUBE_Z_CENTER + u * (z_top - TUBE_Z_CENTER)
        else:
            th_max = math.acos(np.clip((TUBE_Z_CENTER - z_top) / rc, -1.0, 1.0))
            th = v * th_max
            rr, zz = rc * math.sin(th), TUBE_Z_CENTER - rc * math.cos(th)
        if iv == nv:
            zz += 0.00039
        for iu in range(nu):
            a = math.tau * iu / nu
            pts.append(np.array([rr * math.cos(a), rr * math.sin(a), zz]))

    r_top = rc if z_top >= TUBE_Z_CENTER else math.sqrt(max(1e-8, rc * rc - (TUBE_Z_CENTER - z_top) ** 2))
    for ir in range(nr - 1, 0, -1):
        rr = r_top * (ir / nr)
        zz = z_top + 0.00039 * (rr / max(1e-6, r_top)) ** 2.8
        zz += (1.0 - (rr / r_top) ** 3) * ripple_offset(rr, r_top, ripple_age)
        for iu in range(nu):
            a = math.tau * iu / nu
            pts.append(np.array([rr * math.cos(a), rr * math.sin(a), zz]))
    zz_c = z_top + ripple_offset(0.0, r_top, ripple_age)
    pts.append(np.array([0.0, 0.0, zz_c]))
    pts = np.asarray(pts)

    for iu in range(nu):
        faces.append([0, 1 + (iu + 1) % nu, 1 + iu])
    n_rings = nv + (nr - 1)
    for r in range(n_rings - 1):
        r0, r1 = 1 + r * nu, 1 + (r + 1) * nu
        for iu in range(nu):
            j = (iu + 1) % nu
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_rings - 1) * nu
    tc = len(pts) - 1
    for iu in range(nu):
        faces.append([top_r + iu, top_r + (iu + 1) % nu, tc])

    # Smooth vertex normals across top concave meniscus & rounded bottom; crisp radial wall below rim
    v_nrm = np.zeros_like(pts, dtype=float)
    for f in faces:
        p0, p1, p2 = pts[f[0]], pts[f[1]], pts[f[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for vid in f:
            v_nrm[vid] += fn
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))

    rim_start = 1 + (nv - 1) * nu
    fv_norms = []
    for f in faces:
        for vid in f:
            pv = pts[vid]
            if vid >= rim_start:
                nrm = v_nrm[vid]
            elif pv[2] >= TUBE_Z_CENTER:
                nrm = np.array([pv[0], pv[1], 0.0])
                nrm /= max(1e-12, np.linalg.norm(nrm))
            elif pv[2] > TUBE_Z_CENTER - rc + 1e-4:
                nrm = np.array([pv[0], pv[1], pv[2] - TUBE_Z_CENTER])
                nrm /= max(1e-12, np.linalg.norm(nrm))
            else:
                nrm = np.array([0.0, 0.0, -1.0])
            fv_norms.append(nrm)
    return pts, faces, fv_norms


def build_cylinder_liquid_geom(radius, floor_z, height, nu=40, nr=6, tilt_deg=0.0):
    z0 = float(floor_z)
    z1 = z0 + max(0.001, float(height))
    slope = math.tan(math.radians(min(68.0, max(0.0, float(tilt_deg)))))
    def _top_z(x, y):
        rr = math.hypot(x, y)
        men = 0.0004 * (rr / max(1e-6, radius)) ** 2.4
        return float(np.clip(z1 - slope * x + men, z0 + 0.0005, 0.068))
    pts, faces = [], []
    pts.append(np.array([0.0, 0.0, z0]))
    for is_top in (False, True):
        for iu in range(nu):
            a = math.tau * iu / nu
            xx, yy = radius * math.cos(a), radius * math.sin(a)
            zz = _top_z(xx, yy) if is_top else z0
            pts.append(np.array([xx, yy, zz]))
    for ir in range(nr - 1, 0, -1):
        rr = radius * (ir / nr)
        for iu in range(nu):
            a = math.tau * iu / nu
            xx, yy = rr * math.cos(a), rr * math.sin(a)
            pts.append(np.array([xx, yy, _top_z(xx, yy)]))
    pts.append(np.array([0.0, 0.0, _top_z(0.0, 0.0)]))
    pts = np.asarray(pts)

    for iu in range(nu):
        faces.append([0, 1 + (iu + 1) % nu, 1 + iu])
    n_rings = 2 + (nr - 1)
    for r in range(n_rings - 1):
        r0, r1 = 1 + r * nu, 1 + (r + 1) * nu
        for iu in range(nu):
            j = (iu + 1) % nu
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_rings - 1) * nu
    tc = len(pts) - 1
    for iu in range(nu):
        faces.append([top_r + iu, top_r + (iu + 1) % nu, tc])

    v_nrm = np.zeros_like(pts, dtype=float)
    for f in faces:
        p0, p1, p2 = pts[f[0]], pts[f[1]], pts[f[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for vid in f:
            v_nrm[vid] += fn
    v_nrm /= np.maximum(1e-12, np.linalg.norm(v_nrm, axis=1, keepdims=True))
    fv_norms = [v_nrm[vid] for f in faces for vid in f]
    return pts, faces, fv_norms


# Polygonal approximation of the measured clear space inside the glass beaker.
_BEAKER_SIDES = 64
_BEAKER_ANGLE = np.arange(_BEAKER_SIDES) * (math.tau / _BEAKER_SIDES)
_BEAKER_XY = 0.0226 * np.column_stack([np.cos(_BEAKER_ANGLE), np.sin(_BEAKER_ANGLE)])
_BEAKER_CAVITY = np.column_stack([
    np.tile(_BEAKER_XY, (2, 1)),
    np.repeat([0.0031, 0.068], _BEAKER_SIDES),
])
_RING_INDICES = np.arange(_BEAKER_SIDES)
_NEXT_RING_INDICES = (_RING_INDICES + 1) % _BEAKER_SIDES
_BEAKER_EDGES = np.concatenate([
    np.column_stack([_RING_INDICES, _NEXT_RING_INDICES]),
    np.column_stack([_RING_INDICES + _BEAKER_SIDES, _NEXT_RING_INDICES + _BEAKER_SIDES]),
    np.column_stack([_RING_INDICES, _RING_INDICES + _BEAKER_SIDES]),
])


def build_beaker_liquid_geom(volume_ml, up_local):
    """Cut the cavity with a world-horizontal plane at the observed liquid volume."""
    up = np.asarray(up_local, dtype=float)
    heights = _BEAKER_CAVITY @ up
    bottom, rim = float(heights.min()), float(heights.max())
    target_m3 = volume_ml * 1e-6

    def clipped_hull(level):
        inside = heights <= level
        edges = _BEAKER_EDGES[inside[_BEAKER_EDGES[:, 0]] != inside[_BEAKER_EDGES[:, 1]]]
        start, end = edges.T
        alpha = (level - heights[start]) / (heights[end] - heights[start])
        crossings = _BEAKER_CAVITY[start] + alpha[:, None] * (_BEAKER_CAVITY[end] - _BEAKER_CAVITY[start])
        return ConvexHull(np.concatenate([_BEAKER_CAVITY[inside], crossings]))

    def volume_error(level):
        return -target_m3 if level <= bottom else clipped_hull(level).volume - target_m3

    level = brentq(volume_error, bottom, rim, xtol=1e-10)
    hull = clipped_hull(level)
    points = hull.points
    faces = hull.simplices.copy()
    triangles = points[faces]
    winding = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    flip = (winding * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]

    # Smooth only the glass-facing wall. The free surface stays exactly level.
    normals = np.repeat(hull.equations[:, None, :3], 3, axis=1)
    wall = (np.abs(hull.equations[:, 2]) < 1e-8) & ((hull.equations[:, :3] @ up) < 1 - 1e-8)
    radial = points[faces[wall]].copy()
    radial[..., 2] = 0.0
    normals[wall] = radial / np.linalg.norm(radial, axis=2, keepdims=True)
    return points, faces, normals.reshape(-1, 3)


def _apply_mesh(mesh, pts, faces, fv_norms, *, replace_topology=False):
    with Sdf.ChangeBlock():
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, n)) for n in fv_norms]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if replace_topology or not mesh.GetFaceVertexCountsAttr().HasAuthoredValue():
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
        if replace_topology:
            mesh.CreateExtentAttr([Gf.Vec3f(*map(float, pts.min(axis=0))), Gf.Vec3f(*map(float, pts.max(axis=0)))])


def _closed_ring_faces_normals(pts, n_rings, n_u):
    faces = []
    for iu in range(n_u):
        faces.append([0, 1 + (iu + 1) % n_u, 1 + iu])
    for r in range(n_rings - 1):
        r0, r1 = 1 + r * n_u, 1 + (r + 1) * n_u
        for iu in range(n_u):
            j = (iu + 1) % n_u
            faces.append([r0 + iu, r0 + j, r1 + j, r1 + iu])
    top_r = 1 + (n_rings - 1) * n_u
    tc = len(pts) - 1
    for iu in range(n_u):
        faces.append([top_r + iu, top_r + (iu + 1) % n_u, tc])

    # Smooth vertex normals accumulated from adjacent faces
    v_nrm = np.zeros_like(pts, dtype=float)
    for f in faces:
        p0, p1, p2 = pts[f[0]], pts[f[1]], pts[f[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for vid in f:
            v_nrm[vid] += fn
    norms = np.linalg.norm(v_nrm, axis=1, keepdims=True)
    v_nrm = np.divide(v_nrm, np.maximum(norms, 1e-12))
    fv_norms = [v_nrm[vid] for f in faces for vid in f]
    return faces, fv_norms


def build_teardrop_geom(n_z=16, n_u=20):
    """Closed axisymmetric teardrop normalized to equatorial radius 1.0 along +Z tail."""
    ts = np.linspace(0.0, math.pi, n_z + 2)
    r_raw = np.sin(ts) * (0.42 + 0.58 * np.cos(ts * 0.5))
    r_max = float(np.max(r_raw))
    r_prof = r_raw / max(1e-9, r_max)
    z_prof = -1.08 * np.cos(ts) + 0.36 * (0.5 * (1.0 - np.cos(ts))) ** 2
    pts = [np.array([0.0, 0.0, float(z_prof[0])], dtype=float)]
    for iz in range(1, n_z + 1):
        rr, zz = float(r_prof[iz]), float(z_prof[iz])
        for iu in range(n_u):
            a = math.tau * iu / n_u
            pts.append(np.array([rr * math.cos(a), rr * math.sin(a), zz], dtype=float))
    pts.append(np.array([0.0, 0.0, float(z_prof[-1])], dtype=float))
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, n_z, n_u)
    return pts, faces, fv_norms


def build_pendant_drop_geom(tip_world, r_eq, n_z=14, n_u=20):
    """Hanging capillary droplet anchored at pipette tip_world and bulging downward (-Z)."""
    tip = np.asarray(tip_world, dtype=float)
    r_eq = max(0.00015, float(r_eq))
    ts = np.linspace(0.0, math.pi, n_z + 2)
    # Bottom pole (t=0) hangs down; neck (t=pi) meets glass tip cleanly
    s = 0.5 * (1.0 - np.cos(ts))  # 0 bottom -> 1 neck
    r_raw = np.sin(ts) * (0.48 + 0.52 * (1.0 - s)) + 0.24 * (s ** 2.2) * np.sin(ts * 0.5)
    r_prof = r_eq * r_raw / max(1e-9, float(np.max(r_raw)))
    h = 2.45 * r_eq
    z_local = -h * (1.0 - s ** 0.92) + 0.00015 * s
    pts = [tip + np.array([0.0, 0.0, float(z_local[0])], dtype=float)]
    for iz in range(1, n_z + 1):
        rr, zz = float(r_prof[iz]), float(z_local[iz])
        for iu in range(n_u):
            a = math.tau * iu / n_u
            pts.append(tip + np.array([rr * math.cos(a), rr * math.sin(a), zz], dtype=float))
    pts.append(tip + np.array([0.0, 0.0, float(z_local[-1])], dtype=float))
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, n_z, n_u)
    return pts, faces, fv_norms


def build_pour_stream_geom(stream_nodes, n_s=24, n_u=16):
    """Continuous closed parabolic liquid stream mesh from continuity radius Q = pi * r^2 * v."""
    pts_fallback = np.zeros((n_s * n_u + 2, 3), dtype=float)
    if len(stream_nodes) < 2:
        faces, fv_norms = _closed_ring_faces_normals(pts_fallback, n_s, n_u)
        return pts_fallback, faces, fv_norms

    nodes = sorted(stream_nodes, key=lambda n: float(n["age_s"]))
    raw_pos = np.array([n["pos"] for n in nodes], dtype=float)
    raw_vel = np.array([n["vel"] for n in nodes], dtype=float)
    raw_q = np.array([n["rate_ml_s"] for n in nodes], dtype=float)
    age = float(nodes[0]["age_s"])
    if age <= 1.0 / 180.0:
        # The freshest parcel has already fallen one physics tick. Extend its head to the lip.
        raw_pos[0] -= raw_vel[0] * age
        raw_pos[0, 2] -= 4.905 * age * age

    diffs = np.linalg.norm(np.diff(raw_pos, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total_len = float(arc[-1])
    if total_len < 1e-4:
        # Degenerate early pour start: tiny smooth drop at lip
        c = raw_pos[0]
        raw_pos = np.array([c + np.array([0.0, 0.0, 0.0012]), c - np.array([0.0, 0.0, 0.0012])])
        raw_vel = np.array([raw_vel[0], raw_vel[-1]])
        raw_q = np.array([raw_q[0], raw_q[-1]])
        arc = np.array([0.0, 0.0024])
        total_len = 0.0024

    s_grid = np.linspace(0.0, total_len, n_s + 2)
    c_pos = np.column_stack([np.interp(s_grid, arc, raw_pos[:, k]) for k in range(3)])
    c_vel = np.column_stack([np.interp(s_grid, arc, raw_vel[:, k]) for k in range(3)])
    c_q = np.interp(s_grid, arc, raw_q)

    # Gentle spatial smoothing along interior centerline
    for _ in range(2):
        c_pos[1:-1] = 0.25 * c_pos[:-2] + 0.50 * c_pos[1:-1] + 0.25 * c_pos[2:]

    spd = np.linalg.norm(c_vel, axis=1)
    r_phys = np.sqrt(np.maximum(1e-8, (c_q * 1e-6) / (math.pi * np.maximum(spd, 0.11))))
    r_phys = np.clip(r_phys, 0.00042, 0.00285)
    age0 = float(nodes[0]["age_s"])

    # Parallel-transport orthonormal frames along trajectory
    tangents = np.zeros_like(c_pos)
    tangents[0] = c_pos[1] - c_pos[0]
    tangents[-1] = c_pos[-1] - c_pos[-2]
    if n_s >= 1:
        tangents[1:-1] = c_pos[2:] - c_pos[:-2]
    t_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.divide(tangents, np.maximum(t_norm, 1e-12))

    ref = np.array([1.0, 0.0, 0.0]) if abs(float(tangents[0, 0])) < 0.85 else np.array([0.0, 1.0, 0.0])
    n_vec = np.cross(tangents[0], ref)
    n_vec /= max(1e-12, np.linalg.norm(n_vec))

    pts = [c_pos[0].copy()]
    for i in range(1, n_s + 1):
        t = tangents[i]
        # Re-orthogonalize previous normal onto current tangent plane
        n_vec = n_vec - np.dot(n_vec, t) * t
        nn = float(np.linalg.norm(n_vec))
        if nn < 1e-9:
            ref2 = np.array([1.0, 0.0, 0.0]) if abs(float(t[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
            n_vec = np.cross(t, ref2)
            nn = float(np.linalg.norm(n_vec))
        n_vec /= max(1e-12, nn)
        b_vec = np.cross(t, n_vec)

        u = i / (n_s + 1)
        cap_taper = min(1.0, (u / 0.022) ** 0.22) * min(1.0, ((1.0 - u) / 0.028) ** 0.30)
        ripple = 1.0 + 0.075 * math.sin(22.0 * u - 26.0 * age0) * (0.3 + 0.7 * u)
        rr = float(r_phys[i] * cap_taper * ripple)
        for iu in range(n_u):
            a = math.tau * iu / n_u
            pts.append(c_pos[i] + rr * (math.cos(a) * n_vec + math.sin(a) * b_vec))
    pts.append(c_pos[-1].copy())
    pts = np.asarray(pts, dtype=float)
    faces, fv_norms = _closed_ring_faces_normals(pts, n_s, n_u)
    return pts, faces, fv_norms


class BenchSpills:
    """Keep visible deposits after the process model accounts for a table impact."""

    GRID_M = 0.00125
    GRAIN_SPACING_M = 0.0041
    IMPACT_CELL_M = 0.004
    FILM_DEPTH_M = 0.00055

    def __init__(self, stage, zinc, pellet_scale):
        root = "/World/Experiment/PourEffects"
        self.scale = pellet_scale
        self.grains = UsdGeom.PointInstancer.Define(stage, root + "/SpilledZinc")
        targets = zinc.GetPrototypesRel().GetTargets()
        self.grains.CreatePrototypesRel().SetTargets(targets)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        self.grain_base = [
            float(bounds.ComputeLocalBound(stage.GetPrimAtPath(path)).ComputeAlignedRange().GetMin()[2])
            for path in targets
        ]
        self.grains.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        self.film = UsdGeom.Mesh.Define(stage, root + "/SpilledLiquid")
        self.film.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.film.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)

        material = UsdShade.Material.Define(stage, root + "/WetBench")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.038, 0.041, 0.044))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.12)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.57)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(self.film.GetPrim()).Bind(material)

        self.zinc = []
        self.liquid = {}
        self.table_z = 0.0
        self._zinc_dirty = False
        self._liquid_dirty = False

    def land_zinc(self, grain, table_z):
        hit_x, hit_y = (float(value) for value in grain["pos"][:2])
        proto = grain["proto"]
        yaw_angle = math.tau * ((grain["id"] * 0.618033989) % 1.0)
        # Keep each grain near its landing point without drawing several inside one another.
        for slot in count():
            angle = yaw_angle + slot * 2.39996323
            radius = self.GRAIN_SPACING_M * math.sqrt(slot)
            x = hit_x + radius * math.cos(angle)
            y = hit_y + radius * math.sin(angle)
            if all(math.hypot(x - p[0], y - p[1]) >= self.GRAIN_SPACING_M for _, _, p, _ in self.zinc):
                break
        z = table_z - self.scale * self.grain_base[proto] + 0.00005
        yaw = Gf.Quath(math.cos(yaw_angle / 2), 0.0, 0.0, math.sin(yaw_angle / 2))
        self.zinc.append((grain["id"], proto, Gf.Vec3f(x, y, z), yaw))
        self._zinc_dirty = True

    def land_liquid(self, drop, table_z):
        x, y = (float(value) for value in drop["pos"][:2])
        key = round(x / self.IMPACT_CELL_M), round(y / self.IMPACT_CELL_M)
        self.liquid[key] = self.liquid.get(key, 0.0) + drop["ml"]
        self.table_z = table_z
        self._liquid_dirty = True

    def _sync_liquid(self):
        # Grow patches from accumulated volume. Shared vertices make overlapping
        # footprints a single film instead of stacked, flickering surfaces.
        grid = self.GRID_M
        cells = {}
        for (ix, iy), ml in self.liquid.items():
            cx = ix * self.IMPACT_CELL_M / grid
            cy = iy * self.IMPACT_CELL_M / grid
            radius = max(1.0, math.sqrt(ml * 1e-6 / (math.pi * self.FILM_DEPTH_M)) / grid)
            for i in range(math.floor(cx - radius), math.ceil(cx + radius)):
                for j in range(math.floor(cy - radius), math.ceil(cy + radius)):
                    radial = ((i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2) / radius ** 2
                    if radial < 1.0:
                        cells[i, j] = max(cells.get((i, j), 0.0), 1.0 - radial)
        heights = {}
        faces = []
        for (i, j), wetness in sorted(cells.items()):
            corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            faces.extend(corners)
            for corner in corners:
                heights[corner] = max(heights.get(corner, 0.0), wetness)
        ids = {corner: index for index, corner in enumerate(heights)}
        points = [Gf.Vec3f(i * grid, j * grid, self.table_z + 0.00014 + 0.00024 * wetness)
                  for (i, j), wetness in heights.items()]
        self.film.CreatePointsAttr().Set(Vt.Vec3fArray(points))
        self.film.CreateFaceVertexCountsAttr().Set(Vt.IntArray([4] * len(cells)))
        self.film.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([ids[key] for key in faces]))
        self.film.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)

    def sync(self):
        if self._zinc_dirty:
            ids, variants, points, yaw = zip(*self.zinc)
            self.grains.CreateIdsAttr().Set(Vt.Int64Array(ids))
            self.grains.CreateProtoIndicesAttr().Set(Vt.IntArray(variants))
            self.grains.CreatePositionsAttr().Set(Vt.Vec3fArray(points))
            self.grains.CreateOrientationsAttr().Set(Vt.QuathArray(yaw))
            self.grains.CreateScalesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(self.scale)] * len(points)))
            self.grains.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            self._zinc_dirty = False
        if self._liquid_dirty:
            self._sync_liquid()
            self._liquid_dirty = False


class ReactionVFX:
    """Syncs USD renderable state from live physics & process quantities."""

    def __init__(self, stage, zinc_count):
        self.stage = stage
        self.salt_inst = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/MolybdateBeaker/SolidBed"))
        self.salt_base_scales = np.array(
            [[v[0], v[1], v[2]] for v in self.salt_inst.GetScalesAttr().Get()], dtype=float
        )
        self.beaker_liq = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Experiment/MolybdateBeaker/TaskLiquid"))
        self.zinc_pile = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/ZincCup/ZincPile"))
        self.zinc_pile_pos = list(self.zinc_pile.GetPositionsAttr().Get())
        self.zinc_pile_idx = list(self.zinc_pile.GetProtoIndicesAttr().Get())
        self.zinc_pile_ori = list(self.zinc_pile.GetOrientationsAttr().Get())
        self.zinc_pile_scl = list(self.zinc_pile.GetScalesAttr().Get())

        self.tube_zinc = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/ReactionTube/ZincBed"))
        self.tube_liq = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Experiment/ReactionTube/TaskLiquid"))
        self.bubbles = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/ReactionTube/H2Bubbles"))
        self.mo_sh = UsdShade.Shader(stage.GetPrimAtPath("/World/Experiment/Mo154LiquidMat/Mdl"))
        self.zn_sh = UsdShade.Shader(stage.GetPrimAtPath("/World/Experiment/ZincMat/Shader"))
        self.zinc_fly = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/PourEffects/ZincFlight"))
        self.drops_fly = UsdGeom.PointInstancer(stage.GetPrimAtPath("/World/Experiment/PourEffects/LiquidDrops"))
        self.pendant_drop = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Experiment/PourEffects/PendantDrop"))
        self.pour_stream = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Experiment/PourEffects/PourStream"))

        self.pellet_scale = (52.0 / zinc_count) ** (1.0 / 3.0)
        self.spills = BenchSpills(stage, self.zinc_fly, self.pellet_scale)
        self.zinc_bed_slots = zinc_bed_slots(zinc_count)
        rng = np.random.default_rng(7)
        self.pellet_weathering = rng.uniform(0.72, 1.18, zinc_count)
        self.hotspots = self.zinc_bed_slots[-14:]
        self._last_beaker_ml = None
        self._last_beaker_up = None
        self._last_tube_z = None

    def sync(self, state):
        self.spills.sync()
        # 1. MolybdateBeaker solid dissolution & remaining liquid volume
        diss = float(state["dissolved_fraction"])
        if diss >= 0.985:
            self.salt_inst.GetVisibilityAttr().Set("invisible")
        else:
            self.salt_inst.GetVisibilityAttr().Set("inherited")
            scale = max(0.05, 1.0 - diss) ** 0.55
            self.salt_inst.CreateScalesAttr(
                Vt.Vec3fArray([Gf.Vec3f(*(self.salt_base_scales[i] * scale).tolist()) for i in range(len(self.salt_base_scales))])
            )

        b_ml = float(state["molybdate_beaker_ml"])
        b_up = np.asarray(state["moly_beaker_up_local"], dtype=float)
        if b_ml <= 0.001:
            if self._last_beaker_ml != 0.0:
                self.beaker_liq.GetVisibilityAttr().Set("invisible")
                self._last_beaker_ml = 0.0
        elif (not self._last_beaker_ml
              or abs(b_ml - self._last_beaker_ml) >= min(0.02, 0.1 * b_ml)
              or np.linalg.norm(b_up - self._last_beaker_up) > 0.003):
            pts, fac, nrm = build_beaker_liquid_geom(b_ml, b_up)
            _apply_mesh(self.beaker_liq, pts, fac, nrm, replace_topology=True)
            self.beaker_liq.GetVisibilityAttr().Set("inherited")
            self._last_beaker_ml = b_ml
            self._last_beaker_up = b_up

        # 2. ZincCup remaining pile & ReactionTube settled zinc bed
        n_cup = int(state["zinc_in_cup"])
        if n_cup <= 0:
            self.zinc_pile.GetVisibilityAttr().Set("invisible")
        else:
            self.zinc_pile.GetVisibilityAttr().Set("inherited")
            zn_tilt = float(state.get("zinc_cup_tilt_deg", 0.0))
            slide = max(0.0, min(1.0, (zn_tilt - 18.0) / 36.0))
            if slide > 0.02:
                slid_pos = []
                for idx_p, base_p in enumerate(self.zinc_pile_pos[:n_cup]):
                    # Slide granules smoothly down the cup -X wall toward the pouring spout lip (-0.014, y, 0.046)
                    frac = idx_p / max(1, n_cup - 1)
                    tx = -0.0138 + 0.0045 * frac
                    ty = float(base_p[1]) * 0.42
                    tz = 0.0465 - 0.018 * frac
                    px = float(base_p[0]) * (1.0 - slide) + tx * slide
                    py = float(base_p[1]) * (1.0 - slide) + ty * slide
                    pz = float(base_p[2]) * (1.0 - slide) + tz * slide
                    slid_pos.append(Gf.Vec3f(px, py, pz))
                self.zinc_pile.CreatePositionsAttr(Vt.Vec3fArray(slid_pos))
            else:
                self.zinc_pile.CreatePositionsAttr(Vt.Vec3fArray(self.zinc_pile_pos[:n_cup]))
            self.zinc_pile.CreateProtoIndicesAttr(Vt.IntArray(self.zinc_pile_idx[:n_cup]))
            self.zinc_pile.CreateOrientationsAttr(Vt.QuathArray(self.zinc_pile_ori[:n_cup]))
            self.zinc_pile.CreateScalesAttr(Vt.Vec3fArray(self.zinc_pile_scl[:n_cup]))

        n_tube = int(state["zinc_in_tube"])
        if n_tube <= 0:
            self.tube_zinc.GetVisibilityAttr().Set("invisible")
        else:
            self.tube_zinc.GetVisibilityAttr().Set("inherited")
            settled = state["zinc_settled"]
            patina = state["zinc_corrosion_fraction"]
            self.tube_zinc.GetPositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p["pos"]) for p in settled]))
            self.tube_zinc.GetIdsAttr().Set(Vt.Int64Array([p["id"] for p in settled]))
            self.tube_zinc.GetProtoIndicesAttr().Set(Vt.IntArray([p["proto"] for p in settled]))
            self.tube_zinc.GetOrientationsAttr().Set(Vt.QuathArray([pellet_orientation(p) for p in settled]))
            scales = []
            for p in settled:
                erosion = patina * self.pellet_weathering[p["id"]]
                scales.append(Gf.Vec3f(
                    self.pellet_scale * (1.0 - 0.045 * erosion),
                    self.pellet_scale * (1.0 - 0.06 * erosion),
                    self.pellet_scale * (1.0 - 0.10 * erosion),
                ))
            self.tube_zinc.GetScalesAttr().Set(Vt.Vec3fArray(scales))

        # 3. Airborne ballistic particles (zinc & liquid droplets)
        z_flt = state["zinc_flight"]
        if not z_flt:
            self.zinc_fly.GetVisibilityAttr().Set("invisible")
        else:
            self.zinc_fly.GetVisibilityAttr().Set("inherited")
            self.zinc_fly.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p["pos"])) for p in z_flt]))
            self.zinc_fly.CreateProtoIndicesAttr(Vt.IntArray([p["proto"] for p in z_flt]))
            self.zinc_fly.GetIdsAttr().Set(Vt.Int64Array([p["id"] for p in z_flt]))
            self.zinc_fly.GetVelocitiesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p["vel"]) for p in z_flt]))
            self.zinc_fly.GetOrientationsAttr().Set(Vt.QuathArray([pellet_orientation(p) for p in z_flt]))
            self.zinc_fly.GetScalesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(self.pellet_scale)] * len(z_flt)))

        d_flt = state["liquid_flight"]
        if not d_flt:
            self.drops_fly.GetVisibilityAttr().Set("invisible")
        else:
            self.drops_fly.GetVisibilityAttr().Set("inherited")
            self.drops_fly.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p["pos"])) for p in d_flt]))
            self.drops_fly.CreateProtoIndicesAttr(Vt.IntArray([0] * len(d_flt)))
            d_ori, d_scl = [], []
            for p in d_flt:
                vel = np.asarray(p.get("vel", [0.0, 0.0, -0.5]), dtype=float)
                spd = float(np.linalg.norm(vel))
                axis = (-vel / spd) if spd > 1e-4 else np.array([0.0, 0.0, 1.0])
                rot = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), Gf.Vec3d(float(axis[0]), float(axis[1]), float(axis[2])))
                q = rot.GetQuat()
                im = q.GetImaginary()
                d_ori.append(Gf.Quath(float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])))
                r0 = float(p["r"])
                stretch = min(1.30, 1.0 + 0.14 * spd)
                d_scl.append(Gf.Vec3f(r0, r0, r0 * stretch))
            self.drops_fly.CreateOrientationsAttr(Vt.QuathArray(d_ori))
            self.drops_fly.CreateScalesAttr(Vt.Vec3fArray(d_scl))

        pd = state.get("pendant_drop") or {}
        if not pd.get("visible") or float(pd.get("radius_m", 0.0)) <= 0.00015:
            self.pendant_drop.GetVisibilityAttr().Set("invisible")
        else:
            self.pendant_drop.GetVisibilityAttr().Set("inherited")
            p_pts, p_fac, p_nrm = build_pendant_drop_geom(pd["tip_world"], pd["radius_m"])
            _apply_mesh(self.pendant_drop, p_pts, p_fac, p_nrm)

        p_stream = state.get("pour_stream") or []
        if len(p_stream) < 2:
            self.pour_stream.GetVisibilityAttr().Set("invisible")
        else:
            self.pour_stream.GetVisibilityAttr().Set("inherited")
            s_pts, s_fac, s_nrm = build_pour_stream_geom(p_stream)
            _apply_mesh(self.pour_stream, s_pts, s_fac, s_nrm)

        # 4. ReactionTube liquid column + MolybdenumLiquid.mdl reaction + H2 bubbles
        tube_ml = float(state["tube_liquid_ml"])
        if tube_ml <= 0.08:
            self.tube_liq.GetVisibilityAttr().Set("invisible")
            self.bubbles.GetVisibilityAttr().Set("invisible")
            return

        self.tube_liq.GetVisibilityAttr().Set("inherited")
        z_top = state["tube_liquid_surface_local_m"]
        r_age = state["last_ripple_age_s"]
        if (
            self._last_tube_z is None
            or abs(z_top - self._last_tube_z) > 0.00012
            or (r_age is not None and 0.0 <= r_age <= 1.25)
        ):
            self._last_tube_z = z_top
            pts, fac, nrm = build_tube_liquid_geom(z_top, ripple_age=r_age)
            _apply_mesh(self.tube_liq, pts, fac, nrm)

        t_r = float(state["reaction_time_s"])
        acid_factor = float(state["acid_factor"])
        if t_r <= 0.02 or acid_factor <= 0.01:
            self.mo_sh.GetInput("t_react").Set(0.0)
            self.mo_sh.GetInput("coverage").Set(0.0)
            self.mo_sh.GetInput("density_scale").Set(0.0)
            self.mo_sh.GetInput("bulk_strength").Set(0.0)
            self.zn_sh.GetInput("diffuse_color_constant").Set(Gf.Vec3f(0.42, 0.45, 0.50))
            self.zn_sh.GetInput("reflection_roughness_constant").Set(0.34)
            self.bubbles.GetVisibilityAttr().Set("invisible")
            return

        cov = min(1.0, max(0.05, ((t_r / 16.5) ** 0.85) * acid_factor))
        top_plume = min(z_top + 0.001, 0.0160 + max(0.0, z_top - 0.0155) * min(1.0, (t_r / 15.0) ** 0.76))
        bulk = (max(0.0, min(1.0, (t_r - 7.5) / 13.5)) ** 1.30) * 0.95 * acid_factor
        self.mo_sh.GetInput("t_react").Set(float(t_r))
        self.mo_sh.GetInput("plume_top_z").Set(float(top_plume))
        self.mo_sh.GetInput("coverage").Set(float(cov))
        self.mo_sh.GetInput("density_scale").Set(float((163.0 + 202.0 * cov) * acid_factor))
        self.mo_sh.GetInput("bulk_strength").Set(float(bulk))

        patina = state["zinc_corrosion_fraction"]
        self.zn_sh.GetInput("diffuse_color_constant").Set(
            Gf.Vec3f(0.42 - 0.27 * patina, 0.45 - 0.28 * patina, 0.50 - 0.28 * patina)
        )
        self.zn_sh.GetInput("reflection_roughness_constant").Set(float(0.34 + 0.36 * patina))

        # Rising H2 microbubbles & meniscus foam ring
        self.bubbles.GetVisibilityAttr().Set("inherited")
        b_pos, b_scale = [], []
        brng = np.random.default_rng(99)
        n_bub = int(min(450, (80 + 370 * min(1.0, t_r / 3.2)) * acid_factor))
        n_hot = max(1, min(len(self.hotspots), int(max(1, n_tube // 4))))
        for i in range(n_bub):
            hp = self.hotspots[i % n_hot]
            u = (t_r * brng.uniform(0.012, 0.028) / 0.030 + brng.uniform(0.0, 1.0)) % 1.0
            zz = hp[2] + u * max(0.002, z_top - 0.0003 - hp[2])
            wob = 0.00085 * (0.3 + u)
            ang = 18.0 * u + i * 0.7 + t_r * 2.5
            x = hp[0] * (1.0 - 0.15 * u) + wob * math.cos(ang)
            y = hp[1] * (1.0 - 0.15 * u) + wob * math.sin(ang)
            r_xy = math.hypot(x, y)
            if r_xy > 0.0102:
                x *= 0.0102 / r_xy
                y *= 0.0102 / r_xy
            b_pos.append(Gf.Vec3f(float(x), float(y), float(zz)))
            b_scale.append(Gf.Vec3f(float(brng.uniform(0.00017, 0.00042))))
        for i in range(int(min(140, 18 * t_r * acid_factor))):
            a = brng.uniform(0.0, math.tau)
            rr = brng.uniform(0.0086, 0.0106)
            zz = z_top + 0.0004 + 0.0005 * ((rr - 0.0086) / 0.0020)
            b_pos.append(Gf.Vec3f(float(rr * math.cos(a)), float(rr * math.sin(a)), float(zz)))
            b_scale.append(Gf.Vec3f(float(brng.uniform(0.00018, 0.00044))))
        if not b_pos:
            self.bubbles.GetVisibilityAttr().Set("invisible")
        else:
            self.bubbles.CreatePositionsAttr(Vt.Vec3fArray(b_pos))
            self.bubbles.CreateProtoIndicesAttr(Vt.IntArray([0] * len(b_pos)))
            self.bubbles.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1, 0, 0, 0)] * len(b_pos)))
            self.bubbles.CreateScalesAttr(Vt.Vec3fArray(b_scale))
