"""Physically coupled gas reaction, constant-length tubing deformation, liquid leveling, bubbles & cam lock."""
import math
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, Vt
from scipy.spatial.transform import Rotation

from . import apparatus_spec as S
from .scene import APPARATUS


def _build_tube_mesh_points(cradle_angle_deg: float, origin_offset: np.ndarray, radial_sides: int = 26):
    """Exact same smooth coaxial curve as Blender asset -> updates DeliveryTube mesh seamlessly every frame."""
    rad = math.radians(cradle_angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def rot_cradle(v):
        return np.array([v[0] * ca + v[2] * sa, v[1], -v[0] * sa + v[2] * ca], dtype=float)

    # Compute glass elbow exit leg matching build_visual.py Rev 4+
    el_rad = math.radians(S.ELBOW_EXIT_ANGLE_DEG)
    t_el = np.array([math.cos(el_rad), 0.0, math.sin(el_rad)], dtype=float)
    r_bend = 0.012
    z_bend_start = S.BUNG_TOP_LOCAL_Z + 0.008
    sweep = math.pi * 0.5 - el_rad
    ang_end = math.pi - sweep
    p_bend_end = np.array([r_bend + r_bend * math.cos(ang_end), 0.0, z_bend_start + r_bend * math.sin(ang_end)])
    p_el_exit = p_bend_end + t_el * 0.020

    p0_loc = p_el_exit - t_el * 0.010
    p0 = np.asarray(S.CRADLE_PIVOT) + rot_cradle(p0_loc)
    t0 = rot_cradle(t_el)
    t0 /= np.linalg.norm(t0)

    p3 = np.asarray(S.TUBE_RIGHT_END_WORLD, dtype=float)
    t3 = np.array([1.0, 0.0, 0.0], dtype=float)

    q0 = p0 + t0 * 0.010
    q3 = p3 - t3 * 0.010
    span = float(np.linalg.norm(q3 - q0))
    frac = min(1.0, max(0.0, cradle_angle_deg / 65.0))
    arm_l = span * (0.34 * (1.0 - frac) + 0.22 * frac)
    arm_r = span * (0.36 * (1.0 - frac) + 0.44 * frac)
    p1 = q0 + t0 * arm_l + np.array([0.0, 0.005, 0.008 * frac])
    p2 = q3 - t3 * arm_r + np.array([0.0, 0.005, 0.014 * (1.0 - frac) - 0.012 * frac])

    pts = [p0, p0 + t0 * 0.005, q0]
    for i in range(1, 39):
        u = i / 38.0
        mu = 1.0 - u
        pts.append((mu ** 3) * q0 + 3 * (mu ** 2) * u * p1 + 3 * mu * (u ** 2) * p2 + (u ** 3) * q3)
    pts.extend([p3 - t3 * 0.005, p3])
    pts = np.asarray(pts, dtype=float)  # N=43 points in apparatus local frame

    n = len(pts)
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

    up_ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    n0 = np.cross(tangents[0], up_ref)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(tangents[0], n0)
    ns = np.zeros_like(pts)
    bs = np.zeros_like(pts)
    ns[0], bs[0] = n0, b0
    for i in range(1, n):
        tc = tangents[i]
        nc = ns[i - 1] - tc * np.dot(ns[i - 1], tc)
        ln = np.linalg.norm(nc)
        nc = np.cross(tc, [0.0, 1.0, 0.0]) if ln < 1e-6 else nc / ln
        nc /= np.linalg.norm(nc)
        ns[i] = nc
        bs[i] = np.cross(tc, nc)

    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total_len = float(cum[-1])

    radius = S.TUBE_OD * 0.5
    flare = 0.00032
    angles = np.linspace(0.0, math.tau, radial_sides, endpoint=False)
    ca_r, sa_r = np.cos(angles), np.sin(angles)

    verts = np.zeros((n * radial_sides + 2, 3), dtype=np.float32)
    for i in range(n):
        d_end = min(cum[i], total_len - cum[i])
        r_loc = radius
        if d_end < 0.018:
            u = d_end / 0.018
            r_loc = radius + flare * 0.5 * (1.0 + math.cos(math.pi * u))
        ring = pts[i][None, :] + r_loc * (ca_r[:, None] * ns[i][None, :] + sa_r[:, None] * bs[i][None, :])
        verts[i * radial_sides: (i + 1) * radial_sides] = ring
    verts[-2] = pts[0]
    verts[-1] = pts[-1]
    return verts, total_len, span


class GasReactionProcess:
    """Drives chemical kinetics, plunger pneumatic force, tubing bend, powder pour, liquid level & CO2 bubbles."""

    def __init__(self, stage, svi, cfg):
        self.stage = stage
        self.origin = np.asarray(cfg["environment"]["workspace_origin_m"], dtype=float)
        self.cfg = cfg["apparatus"]
        self.target_gas_ml = float(self.cfg.get("target_gas_volume_ml", S.TARGET_GAS_VOLUME_ML))
        self.tau_s = float(self.cfg.get("reaction_tau_s", S.REACTION_TAU_S))

        # Rigid body views for real PhysX state reads
        self.plunger_v = svi.create_rigid_body_view(APPARATUS + "/SyringePlunger")
        self.m1_v = svi.create_rigid_body_view(APPARATUS + "/Marker1")
        self.m2_v = svi.create_rigid_body_view(APPARATUS + "/Marker2")
        self.lock_v = svi.create_rigid_body_view(APPARATUS + "/Marker2LockLever")
        self.cradle_v = svi.create_rigid_body_view(APPARATUS + "/CradleAssembly")

        # Joint drives
        self.plunger_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(APPARATUS + "/PlungerJoint"), "linear")
        self.m2_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(APPARATUS + "/Marker2Joint"), "linear")
        self.lock_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(APPARATUS + "/Marker2LockJoint"), "angular")

        # Tube mesh (find actual Mesh prim under /World/Apparatus/DeliveryTube)
        self.tube_mesh = None
        tp = stage.GetPrimAtPath(APPARATUS + "/DeliveryTube")
        for p in (tp, *tp.GetChildren()):
            if p.IsA(UsdGeom.Mesh):
                self.tube_mesh = UsdGeom.Mesh(p)
                break
        self.tube_n_verts = len(self.tube_mesh.GetPointsAttr().Get()) if self.tube_mesh else 0
        self.last_tube_deg = -999.0

        # Baking soda pile inside vial & vinegar liquid leveling
        self.soda_prim = stage.GetPrimAtPath(APPARATUS + "/CradleAssembly/SampleVialRoot/BakingSodaPile")
        self.soda_scale_op = None
        if self.soda_prim.IsValid():
            xf = UsdGeom.Xformable(self.soda_prim)
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    self.soda_scale_op = op
                    break
            if self.soda_scale_op is None:
                self.soda_scale_op = xf.AddScaleOp()

        self.vinegar_prim = stage.GetPrimAtPath(APPARATUS + "/CradleAssembly/VinegarLiquid")
        self.vinegar_rot_op = None
        if self.vinegar_prim.IsValid():
            xf = UsdGeom.Xformable(self.vinegar_prim)
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                    self.vinegar_rot_op = op
                    break
            if self.vinegar_rot_op is None:
                self.vinegar_rot_op = xf.AddRotateYOp()

        # Powder grain pool & CO2 bubble pool
        self.grains = []
        for i in range(32):
            gp = stage.GetPrimAtPath(f"{APPARATUS}/CradleAssembly/FallingPowderPool/Grain_{i:02d}")
            if gp.IsValid():
                xf = UsdGeom.Xformable(gp)
                t_op = xf.GetOrderedXformOps()[0]
                self.grains.append((UsdGeom.Imageable(gp), t_op))
        self.bubbles = []
        rng = np.random.default_rng(int(cfg.get("seed", 68)))
        for i in range(64):
            bp = stage.GetPrimAtPath(f"{APPARATUS}/CradleAssembly/ReactionBubblePool/Bubble_{i:02d}")
            if bp.IsValid():
                xf = UsdGeom.Xformable(bp)
                t_op = xf.GetOrderedXformOps()[0]
                r_frac = math.sqrt(float(rng.uniform(0.02, 0.88)))
                ang = float(rng.uniform(0.0, math.tau))
                phase = float(rng.uniform(0.0, 1.0))
                speed = float(rng.uniform(1.6, 3.2))
                self.bubbles.append((UsdGeom.Imageable(bp), t_op, r_frac, ang, phase, speed))

        self.foam_prim = stage.GetPrimAtPath(APPARATUS + "/CradleAssembly/ReactionFoamRing")
        self.foam_img = UsdGeom.Imageable(self.foam_prim) if self.foam_prim.IsValid() else None
        self.foam_scale = None
        if self.foam_prim.IsValid():
            for op in UsdGeom.Xformable(self.foam_prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    self.foam_scale = op

        # Process state variables
        self.powder_in_vial = 1.0          # Fraction of 0.10 g still in sample vial
        self.powder_in_vinegar = 0.0       # Unreacted fraction now in vinegar
        self.reacted_fraction = 0.0        # Reacted fraction -> produces CO2
        self.gas_produced_ml = 0.0
        self.gas_rate_ml_s = 0.0
        self.pour_started = False
        self.lock_detent_latched = False
        self.lock_brake_active = False
        self.step_count = 0
        self._prev_plunger_x = None
        self._smooth_plunger_vel = 0.0

    def read_state(self) -> dict:
        p_tf = self.plunger_v.get_transforms()[0]
        p_vel = self.plunger_v.get_velocities()[0]
        m1_tf = self.m1_v.get_transforms()[0]
        m2_tf = self.m2_v.get_transforms()[0]
        lk_tf = self.lock_v.get_transforms()[0]
        cr_tf = self.cradle_v.get_transforms()[0]
        cr_vel = self.cradle_v.get_velocities()[0]

        plunger_x = float(p_tf[0] - self.origin[0])
        m1_x = float(m1_tf[0] - self.origin[0])
        m2_x = float(m2_tf[0] - self.origin[0])

        # Cradle tilt around +Y (deg)
        rot_c = Rotation.from_quat(cr_tf[3:7])
        cradle_deg = float(math.degrees(rot_c.as_rotvec()[1]))

        # Lock lever relative rotation around +Y relative to Marker2 (deg)
        rot_m2 = Rotation.from_quat(m2_tf[3:7])
        rot_lk = Rotation.from_quat(lk_tf[3:7])
        rel_lk = rot_m2.inv() * rot_lk
        lock_deg = float(math.degrees(rel_lk.as_rotvec()[1]))

        return {
            "plunger_x_m": plunger_x,
            "plunger_ml": float(S.x_to_volume(plunger_x)),
            "plunger_vel_m_s": float(self._smooth_plunger_vel),
            "marker1_x_m": m1_x,
            "marker1_ml": float(S.x_to_volume(m1_x)),
            "marker2_x_m": m2_x,
            "marker2_ml": float(S.x_to_volume(m2_x)),
            "lock_deg": lock_deg,
            "lock_braked": self.lock_brake_active,
            "cradle_deg": cradle_deg,
            "cradle_angvel_deg_s": float(math.degrees(cr_vel[4])),
            "powder_in_vial": float(self.powder_in_vial),
            "reacted_fraction": float(self.reacted_fraction),
            "gas_produced_ml": float(self.gas_produced_ml),
            "gas_rate_ml_s": float(self.gas_rate_ml_s),
            "gas_path_intact": bool(-5.0 <= cradle_deg <= S.CRADLE_STOP_DEG + 5.0),
        }

    def step(self, dt: float, sim_t: float, update_visuals: bool = True) -> dict:
        self.step_count += 1
        st = self.read_state()
        if self._prev_plunger_x is None:
            self._prev_plunger_x = st["plunger_x_m"]
            self._smooth_plunger_vel = 0.0
        else:
            raw_v = (st["plunger_x_m"] - self._prev_plunger_x) / max(dt, 1e-6)
            alpha = dt / (0.15 + dt)
            self._smooth_plunger_vel = (1.0 - alpha) * self._smooth_plunger_vel + alpha * raw_v
            self._prev_plunger_x = st["plunger_x_m"]
        st["plunger_vel_m_s"] = float(self._smooth_plunger_vel)
        cradle_deg = st["cradle_deg"]
        lock_deg = st["lock_deg"]

        # 1. Over-center cam lock lever physics & Marker 2 brake friction
        if not self.lock_detent_latched and lock_deg >= 35.0:
            self.lock_detent_latched = True
            self.lock_drive.GetTargetPositionAttr().Set(S.LOCK_ENGAGED_DEG)
        elif self.lock_detent_latched and lock_deg < 28.0:
            self.lock_detent_latched = False
            self.lock_drive.GetTargetPositionAttr().Set(S.LOCK_UNLOCKED_DEG)

        should_brake = lock_deg >= float(self.cfg.get("lock_engaged_min_deg", S.LOCK_THRESHOLD_DEG))
        if should_brake != self.lock_brake_active:
            self.lock_brake_active = should_brake
            self.m2_drive.GetDampingAttr().Set(650.0 if should_brake else 18.0)

        # 2. Gravity-triggered NaHCO3 powder pour from suspended inner vial when cradle tilts past trigger angle
        pour_rate = 0.0
        if cradle_deg >= S.CRADLE_POUR_TRIGGER_DEG and self.powder_in_vial > 0.0:
            self.pour_started = True
            excess = min(1.0, (cradle_deg - S.CRADLE_POUR_TRIGGER_DEG) / max(1.0, S.CRADLE_STOP_DEG - S.CRADLE_POUR_TRIGGER_DEG))
            pour_rate = (0.35 + 1.35 * excess)  # Empties 100% of 0.10 g powder in ~0.70 s at 65 deg stop!
            dp = min(self.powder_in_vial, pour_rate * dt)
            self.powder_in_vial = max(0.0, self.powder_in_vial - dp)
            self.powder_in_vinegar += dp

        # 3. First-order acid-carbonate reaction kinetics -> CO2 gas volume pushes plunger via pneumatic force drive
        if self.powder_in_vinegar > 1e-6:
            d_react = (self.powder_in_vinegar / self.tau_s) * dt
            d_react = min(self.powder_in_vinegar, d_react)
            self.powder_in_vinegar -= d_react
            self.reacted_fraction = min(1.0, self.reacted_fraction + d_react)
            self.gas_rate_ml_s = (d_react / dt) * self.target_gas_ml
            self.gas_produced_ml = self.reacted_fraction * self.target_gas_ml
            pass
        else:
            self.gas_rate_ml_s *= max(0.0, 1.0 - 4.0 * dt)

        # Real physical Boyle pneumatic pressure force on horizontal syringe plunger face (5.0 mL + V_CO2)
        x_eq = S.volume_to_x(S.PLUNGER_INITIAL_ML + self.gas_produced_ml)
        # Real isothermal gas column stiffness K = P_atm * A / L (~2200 N/m for 100 mL syringe)
        f_gas = float(np.clip(2200.0 * (x_eq - st["plunger_x_m"]), -4.2, 4.2))
        if abs(f_gas) > 1e-4:
            self.plunger_v.apply_forces(np.array([[f_gas, 0.0, 0.0]], dtype=np.float32), np.array([0], dtype=np.int32))

        # 4. Continuous visual updates (tubing bend, powder fall, bubbles, foam, liquid tilt)
        if update_visuals and (self.step_count % 4 == 0):
            # Delivery tubing follows exact measured cradle angle
            if self.tube_mesh is not None and abs(cradle_deg - self.last_tube_deg) > 0.08:
                verts, _, _ = _build_tube_mesh_points(cradle_deg, self.origin)
                if len(verts) == self.tube_n_verts:
                    self.tube_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
                    self.last_tube_deg = cradle_deg

            # Shrink baking soda pile inside vial smoothly as it pours out
            if self.soda_scale_op is not None:
                if self.powder_in_vial <= 0.01:
                    UsdGeom.Imageable(self.soda_prim).MakeInvisible()
                else:
                    s_xy = 0.35 + 0.65 * (self.powder_in_vial ** 0.4)
                    self.soda_scale_op.Set(Gf.Vec3f(float(s_xy), float(s_xy), float(max(0.05, self.powder_in_vial))))

            # Keep vinegar surface partially level under gravity while staying cleanly inside conical walls
            if self.vinegar_rot_op is not None:
                self.vinegar_rot_op.Set(-0.22 * cradle_deg)

            # Falling white powder grains during active pouring
            if pour_rate > 0.02 and self.powder_in_vial > 0.01:
                rad = math.radians(cradle_deg)
                # World gravity (0,0,-1) expressed in cradle-local coords (rotated by +rad about +Y)
                g_loc = np.array([math.sin(rad), 0.0, -math.cos(rad)])
                mouth = np.array([S.VIAL_LOCAL_POS[0] + 0.004, S.VIAL_LOCAL_POS[1], S.VIAL_LOCAL_POS[2] + 0.010])
                for idx, (img, t_op) in enumerate(self.grains):
                    u = (sim_t * 3.8 + idx / len(self.grains)) % 1.0
                    pos = mouth + g_loc * (0.044 * (u ** 1.4)) + np.array([0.002 * math.sin(idx * 2.3), 0.002 * math.cos(idx * 1.7), 0.0])
                    t_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
                    img.MakeVisible()
            else:
                for img, _ in self.grains:
                    img.MakeInvisible()

            # Effervescent CO2 bubbles rising through 10 mL vinegar proportional to real reaction rate
            intensity = min(1.0, self.gas_rate_ml_s / 6.5)
            n_active = int(round(intensity * len(self.bubbles)))
            z_floor = S.FLASK_INNER_FLOOR_LOCAL_Z + 0.0008
            h_liq = 0.0062
            r_max = S.FLASK_INNER_RADIUS - 0.0030
            for idx, (img, t_op, rf, ang, ph, spd) in enumerate(self.bubbles):
                if idx < n_active:
                    u = (sim_t * spd + ph) % 1.0
                    rr = rf * r_max * (1.0 - 0.12 * u)
                    bx = rr * math.cos(ang + 0.8 * u)
                    by = rr * math.sin(ang + 0.8 * u)
                    bz = z_floor + u * (h_liq + 0.0012)
                    t_op.Set(Gf.Vec3d(bx, by, bz))
                    img.MakeVisible()
                else:
                    img.MakeInvisible()

            if self.foam_img is not None and self.foam_scale is not None:
                if intensity > 0.08:
                    self.foam_img.MakeVisible()
                    sc = 0.30 + 0.70 * min(1.0, intensity * 1.25)
                    self.foam_scale.Set(Gf.Vec3f(float(sc), float(sc), float(0.5 + 0.8 * intensity)))
                else:
                    self.foam_img.MakeInvisible()

        st["powder_in_vial"] = float(self.powder_in_vial)
        st["reacted_fraction"] = float(self.reacted_fraction)
        st["gas_produced_ml"] = float(self.gas_produced_ml)
        st["gas_rate_ml_s"] = float(self.gas_rate_ml_s)
        st["lock_braked"] = self.lock_brake_active
        return st
