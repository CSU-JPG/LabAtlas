"""Independent native 3D tensile-cable validation.

Metadata pendulum.cable is agreed with cable_native's author. No prototype
constructor is used. Only getters and contact subscriptions touch the simulator.
Pure geometry/energy/reference functions below import without Kit.
"""
import copy
import math
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from . import validate as legacy

array = legacy._array
rotation = legacy._rotation


def release_axes(relative, gravity):
    down = np.asarray(gravity, dtype=float)
    down = down / np.linalg.norm(down)
    relative = np.asarray(relative, dtype=float)
    lateral = relative - down * (relative @ down)
    if np.linalg.norm(lateral) < 1e-9:
        raise ValueError("Release geometry cannot define a swing plane at vertical")
    lateral /= np.linalg.norm(lateral)
    normal = np.cross(down, lateral)
    normal /= np.linalg.norm(normal)
    return lateral, normal, down


def inclination(relative, down):
    relative = np.asarray(relative, dtype=float)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(relative, down)), relative @ down))


def rigid_energy(mass, inertia_world, com, velocity_com, angular, gravity):
    v, w = np.asarray(velocity_com), np.asarray(angular)
    return (.5 * mass * float(v @ v) + .5 * float(w @ inertia_world @ w),
            -mass * float(np.asarray(gravity) @ np.asarray(com)))


def independent_spin_energy(inertia_world, angular, hook_axis_world, hook_height):
    w = np.asarray(angular)
    if hook_height < 1e-12:
        return .5 * float(w @ inertia_world @ w)
    axis = np.asarray(hook_axis_world)
    axis = axis / np.linalg.norm(axis)
    parallel = axis * float(w @ axis)
    return .5 * float(parallel @ inertia_world @ parallel)


class CableReference:
    """Finite-amplitude low-mode reference from actual line/hook masses and lengths.

    Each point group contains one native line node and its tiny Cartesian/Out
    helpers. Their masses are included; reference lumps those tiny helpers at
    their node, while measured KE/PE always uses their actual native positions.
    The final hook is a separate rotational coordinate with actual transverse I.
    At a COM attachment h=0, free Bob spin is absent from the swing reference.
    This is a low-mode approximation, not a claim that the 3D cable is constrained
    to it. Higher-mode dynamics remain in measured total energy and can fail 1% T.
    """
    def __init__(self, segment_lengths, node_masses, bob_mass, hook_height,
                 transverse_inertia, gravity=9.81):
        self.lengths = np.asarray(segment_lengths, dtype=float)
        self.node_masses = np.asarray(node_masses, dtype=float)
        self.bob_mass, self.hook = float(bob_mass), float(hook_height)
        self.inertia, self.g = float(transverse_inertia), float(gravity)
        if (len(self.lengths) != len(self.node_masses) + 1 or
                np.any(self.lengths <= 0) or np.any(self.node_masses < 0) or self.bob_mass <= 0):
            raise ValueError("Invalid actual line-reference geometry/masses")
        self.links = np.r_[self.lengths, self.hook] if self.hook > 1e-12 else self.lengths.copy()
        self.masses = np.r_[self.node_masses, self.bob_mass]
        n = len(self.links)
        M, K = np.zeros((n, n)), np.zeros(n)
        self.ends = list(range(len(self.node_masses))) + [n - 1]
        for mass, end in zip(self.masses, self.ends):
            jac = np.zeros(n); jac[:end + 1] = self.links[:end + 1]
            M += mass * np.outer(jac, jac)
            K[:end + 1] += mass * self.g * self.links[:end + 1]
        if self.hook > 1e-12:
            M[-1, -1] += self.inertia
        values, vectors = eigh(np.diag(K), M)
        selected = np.flatnonzero(values > 0)[0]
        mode = vectors[:, selected]
        scale = float(self.links @ mode) / float(self.links.sum())
        self.mode = mode / scale
        self.coordinate_limit = math.pi / float(np.max(np.abs(self.mode)))
        self.small_period = 2 * math.pi / math.sqrt(float(values[selected]))
        self.mass_matrix, self.gravity_stiffness = M, K

    def state(self, coordinate):
        angles = self.mode * coordinate
        x = np.cumsum(self.links * np.sin(angles))
        z = np.cumsum(self.links * np.cos(angles))
        dx = np.cumsum(self.links * self.mode * np.cos(angles))
        dz = np.cumsum(-self.links * self.mode * np.sin(angles))
        potential, metric, derivative = 0., 0., 0.
        for mass, end in zip(self.masses, self.ends):
            potential += mass * self.g * float(self.links[:end + 1].sum() - z[end])
            metric += mass * float(dx[end]**2 + dz[end]**2)
            derivative += -mass * self.g * dz[end]
        if self.hook > 1e-12:
            metric += self.inertia * self.mode[-1]**2
        tilt = math.atan2(x[-1], z[-1])
        tilt_rate = (z[-1] * dx[-1] - x[-1] * dz[-1]) / (x[-1]**2 + z[-1]**2)
        return float(potential), float(metric), float(tilt), float(tilt_rate), float(derivative)

    def coordinate(self, angle_rad):
        if abs(angle_rad) < 1e-12:
            return 0.
        sign = 1. if angle_rad >= 0 else -1.
        target = abs(float(angle_rad))
        if not math.isfinite(target):
            raise ValueError("Nonfinite cable reference angle")
        upper = min(max(1., target * 2.), self.coordinate_limit)
        if self.state(upper)[2] < target:
            upper = self.coordinate_limit
            if self.state(upper)[2] < target:
                raise ValueError("Angle lies outside the cable reference branch")
        return sign * brentq(lambda a: self.state(a)[2] - target, 0., upper)

    def amplitude(self, angle_rad, orbital_rate):
        """Equivalent turning angle, or None outside the oscillation reference."""
        if not math.isfinite(angle_rad) or not math.isfinite(orbital_rate):
            return None
        try:
            a = self.coordinate(angle_rad)
        except ValueError:
            return None
        potential, metric, _, rate, _ = self.state(a)
        if not math.isfinite(rate) or abs(rate) < 1e-12:
            return None
        speed = orbital_rate / rate
        energy = potential + .5 * metric * speed * speed
        if not math.isfinite(energy):
            return None
        if energy <= 0:
            return 0.
        upper = min(max(abs(a) + .1, .2), self.coordinate_limit)
        upper_potential = self.state(upper)[0]
        while upper_potential < energy and upper < min(1.6, self.coordinate_limit):
            upper = min(upper * 1.5, self.coordinate_limit)
            upper_potential = self.state(upper)[0]
        if upper_potential < energy:
            return None
        turn = brentq(lambda x: self.state(x)[0] - energy, 0., upper)
        return math.degrees(abs(self.state(turn)[2]))

    def period(self, amplitude_rad):
        try:
            maximum = abs(self.coordinate(amplitude_rad))
        except ValueError:
            return None
        if maximum < 1e-7:
            return self.small_period
        energy, _, _, _, turning_slope = self.state(maximum)
        if turning_slope <= 1e-14:
            return None
        def integrand(u):
            a = maximum * math.sin(u)
            potential, metric, _, _, _ = self.state(a)
            gap = energy - potential
            if gap <= 1e-14 * max(energy, 1e-20):
                _, metric, _, _, slope = self.state(maximum)
                return math.sqrt(metric * maximum / slope)
            return maximum * math.cos(u) * math.sqrt(metric / (2 * gap))
        return 4 * quad(integrand, 0., math.pi / 2, epsabs=1e-9, epsrel=1e-8)[0]

    def summary(self):
        return {"segment_lengths_m": self.lengths.tolist(), "node_group_masses_kg": self.node_masses.tolist(),
                "bob_group_mass_kg": self.bob_mass, "hook_height_m": self.hook,
                "hook_transverse_inertia_kg_m2": self.inertia, "small_mode_period_s": self.small_period,
                "low_mode": self.mode.tolist(), "method": "Actual serial point masses plus free hook body; finite-amplitude low-mode energy quadrature",
                "approximation": "Tiny Cartesian helper masses lumped at their physical node only in period reference; all measured energies use individual native states"}


class Validator(legacy.Validator):
    DT = 1 / 480

    # Small real side swing is accepted relative to the nominal 30-degree swing amplitude.
    SIDE_EXCURSION_FRACTION = .02

    def plane_limit_m(self, group):
        return self.lengths[int(group)] * math.sin(math.radians(self.ANGLE_DEG)) * self.SIDE_EXCURSION_FRACTION

    def _configure_relative_tolerance(self, tolerance):
        self.relative_error_tolerance = tolerance
        self.ANGLE_TOL_DEG = self.ANGLE_DEG * tolerance
        self.SIDE_EXCURSION_FRACTION = tolerance
        self.PERIOD_ERROR = self.PERIOD_CV = tolerance
        self.ENERGY_GROWTH = self.ENERGY_SPAN = tolerance

    def __init__(self, stage, metadata, *, either_hand=False, relative_error_tolerance=None,
                 require_release_attachment_rest=True):
        self.require_release_attachment_rest = require_release_attachment_rest
        if relative_error_tolerance is not None:
            self._configure_relative_tolerance(relative_error_tolerance)
        import omni.usd, omni.physx
        from pxr import Usd, UsdGeom, UsdPhysics, PhysicsSchemaTools, Tf
        from isaacsim.core.experimental.prims import RigidPrim
        self.stage, self.metadata = stage, metadata
        self.UsdGeom, self.UsdPhysics = UsdGeom, UsdPhysics
        self._context, self._decode = omni.usd.get_context(), PhysicsSchemaTools.intToSdfPath
        self._stage_identifier = stage.GetRootLayer().identifier
        hz = float(metadata["physics_hz"])
        if hz not in (480., 960.):
            raise ValueError("3D cable validation requires an explicitly selected 480 or 960 Hz capability")
        self.dt = self.DT = 1 / hz
        from isaacsim.core.api import World
        world = World.instance()
        if world is None or abs(float(world.get_physics_dt()) - self.dt) > 1e-12:
            raise ValueError("Actual initialized World timestep differs from cable validator")
        self.spec = metadata["pendulum"]; self.root = self.spec["root"]
        self.cable_spec = self.spec["cable"]
        self.paths = {key: self.spec[key] for key in ("bob", "support", "drum")}
        self.joints = dict(self.spec["joints"])
        self.joints["feed"] = self.cable_spec["feed_joint"]
        from pxr import PhysxSchema
        for anchor in (metadata["robot"]["anchor"], self.joints["anchor"]):
            api = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(anchor))
            if api.GetEnabledSelfCollisionsAttr().Get() is not True:
                raise ValueError("Self collisions must remain enabled on both task articulations")
        self.line_per_turn = float(self.spec["length_per_turn_m"])
        self.radius_reel = self.line_per_turn / (2 * math.pi)
        self.lengths = list(map(float, metadata["groups"]))
        if len(self.lengths) != 2 or self.lengths[1] <= self.lengths[0]:
            raise ValueError("Two increasing actual COM-length groups required")
        self.robot_root, self.arms, self.roles = metadata["robot"]["root"], metadata["robot"]["arms"], metadata["roles"]
        self.bob_arm, self.wheel_arm = self.roles["bob_arm"], self.roles["wheel_arm"]
        if self.bob_arm == self.wheel_arm or set(self.arms) != {"left", "right"}:
            raise ValueError("Two distinct roles in the same dual-arm robot required")
        self.bob_hands = tuple(self.arms) if either_hand else (self.bob_arm,)
        self.wheel_hands = tuple(self.arms) if either_hand else (self.wheel_arm,)
        self._bob_contact_s = dict.fromkeys(self.bob_hands, 0.)
        self.fingers = {s: list(a["fingers"]) for s, a in self.arms.items()}
        self.hands = [p for s in ("left", "right") for p in [self.arms[s]["hand"], *self.fingers[s]]]
        self.fixed_paths = {"arm_base_" + s: a["base"] for s, a in self.arms.items()}
        if metadata["robot"].get("base"):
            self.fixed_paths["robot_base"] = metadata["robot"]["base"]
        bodies = [p for p in Usd.PrimRange(stage.GetPrimAtPath(self.root))
                  if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False]
        self._mechanism_body_paths = tuple(str(p.GetPath()) for p in bodies)
        self._dynamic_paths = tuple(p for p in self._mechanism_body_paths if p != self.paths["support"])
        claimed = self.cable_spec.get("all_dynamic_link_paths")
        if claimed is not None and set(claimed) != set(self._dynamic_paths):
            raise ValueError("Metadata dynamic inventory omits or adds native mechanism bodies")
        self.node_paths = list(self.cable_spec["node_paths"])
        self.out_paths = list(self.cable_spec["out_paths"])
        if len(self.node_paths) != len(self.out_paths):
            raise ValueError("Line-node and outgoing-loadcell order must agree")
        all_paths = set(self._mechanism_body_paths) | set(self.hands) | set(self.fixed_paths.values())
        self.views = {p: RigidPrim(p) for p in sorted(all_paths)}
        self._body_view = RigidPrim(sorted(all_paths)); self._body_paths = tuple(self._body_view.paths)
        self._body_indices = {p: i for i, p in enumerate(self._body_paths)}
        if set(self._body_paths) != all_paths:
            raise ValueError("Rigid-body inventory does not match native views")
        self._body_states = None; self._native_mass = {}
        for path in self._mechanism_body_paths:
            view = self.views[path]; com, axes = view.get_coms()
            self._native_mass[path] = {"mass_kg": float(array(view.get_masses()).ravel()[0]),
                "com_local_m": array(com).reshape(-1, 3)[0],
                "com_rotation": rotation(array(axes).reshape(-1, 4)[0]),
                "inertia_local": array(view.get_inertias()).reshape(-1, 3, 3)[0]}
        labels = {v: k for k, v in self.paths.items()}
        self.mass_properties = {labels.get(p, p): value for p, value in self._native_mass.items()}
        self.mass = self._native_mass[self.paths["bob"]]["mass_kg"]
        spheres = [p for p in Usd.PrimRange(stage.GetPrimAtPath(self.paths["bob"]))
                   if p.IsA(UsdGeom.Sphere) and p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(spheres) != 1:
            raise ValueError("Expected the same actual analytic Bob sphere collider")
        self.bob_radius = float(UsdGeom.Sphere(spheres[0]).GetRadiusAttr().Get())
        self.gravity = None
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim)
                direction = np.asarray(scene.GetGravityDirectionAttr().Get(), dtype=float)
                self.gravity = direction / np.linalg.norm(direction) * scene.GetGravityMagnitudeAttr().Get()
                from pxr import PhysxSchema
                authored_hz = PhysxSchema.PhysxSceneAPI(prim).GetTimeStepsPerSecondAttr().Get()
                if abs(authored_hz - hz) > 1e-9:
                    raise ValueError("Native scene timestep and validation metadata differ")
                break
        if self.gravity is None or not np.isfinite(self.gravity).all():
            raise ValueError("Actual finite physical gravity is required")
        root_prim = stage.GetPrimAtPath(self.root)
        self.detent = {"amplitude_Nm": float(root_prim.GetAttribute("pendulum:detentAmplitudeNm").Get()),
            "count": int(root_prim.GetAttribute("pendulum:detentCountPerTurnEstimate").Get()),
            "damping_Nm_s_rad": float(root_prim.GetAttribute("pendulum:detentViscousDampingNmSPerRad").Get())}
        self.pivot_local = np.asarray(self.cable_spec["pivot_local_m"], dtype=float)
        self.hook_local = np.asarray(self.cable_spec["hook_local_m"], dtype=float)
        self.mounts, self.lift_root = dict(metadata["lift"]["mounts"]), metadata["lift"]["root"]
        self._fixed_initial = {k: legacy._state(self.views[v])[:2] for k, v in self.fixed_paths.items()}
        self._mount_initial = {s: self._frame(p) for s, p in self.mounts.items()}
        self._support_initial = legacy._state(self.views[self.paths["support"]])[:2]
        self._adjacent, self._mech_adjacent, self._parent, self._joint_for_child = set(), set(), {}, {}
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim); aa, bb = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not aa or not bb or joint.GetJointEnabledAttr().Get() is False:
                continue
            def body(path):
                p = stage.GetPrimAtPath(path)
                while p and not p.HasAPI(UsdPhysics.RigidBodyAPI):
                    p = p.GetParent()
                return str(p.GetPath()) if p else str(path)
            a, b = body(aa[0]), body(bb[0]); pair = frozenset((a, b))
            if legacy._under(a, self.robot_root) and legacy._under(b, self.robot_root):
                self._adjacent.add(pair)
            if a in self._mechanism_body_paths and b in self._mechanism_body_paths:
                self._mech_adjacent.add(pair); self._parent[b] = a; self._joint_for_child[b] = joint
        self._fixed_helpers = self._support_fixed_helpers()
        declared_fixed = self.cable_spec.get("fixed_helper_paths")
        if declared_fixed is not None and set(declared_fixed) != self._fixed_helpers:
            raise ValueError("Declared fixed helpers do not match actual FixedJoint paths to Support")
        self._fixed_helper_initial = {p: legacy._state(self.views[p])[:2] for p in self._fixed_helpers}
        self.wheel_joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(self.joints["wheel"]))
        self._wheel_frame0 = self._gf_rotation(self.wheel_joint.GetLocalRot0Attr().Get())
        self._wheel_frame1 = self._gf_rotation(self.wheel_joint.GetLocalRot1Attr().Get())
        self._wheel_axis = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[self.wheel_joint.GetAxisAttr().Get()]]
        self._hand_corners = {}
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"], False, True)
        for path in self.hands:
            box = bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
            p, q = legacy._state(self.views[path])[:2]
            self._hand_corners[path] = rotation(q).inv().apply(np.array([box.GetCorner(i) for i in range(8)]) - p)
        self.rows, self.contacts, self.failures = [], [], []
        self.unexpected_contacts, self.contact_errors, self.events = [], [], []
        self.trials = [self._empty_trial(i) for i in range(2)]
        self.adjustment = self.capture = self.initial = None; self.mode = "short_preparation"
        self._expert = None; self._last_step = -1; self._cursor = 0; self._touch = {}
        self._mech = self._robot_indices = self._pose_beta = self._wrapped_beta = None
        self._plane = None; self._reference = None; self._references = {}
        self._protected = self._invariant_snapshot()
        self.tension_calibration = {"verified": False, "source": "Native Bob fixed-loadcell incoming wrench projected along actual final cable segment", "samples": []}
        self._subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._on_usd_change, stage)

    def _invariant_snapshot(self):
        if not hasattr(self, "_invariant_handles"):
            attrs, rels, prims = [], [], []
            for prim in self._prims():
                if prim.IsA(self.UsdPhysics.Joint) or prim.HasAPI(self.UsdPhysics.RigidBodyAPI):
                    prims.append(prim)
                for attr in prim.GetAttributes():
                    name = attr.GetName()
                    if (name.startswith(("physxTendon", "physxMimicJoint", "pendulum:")) or
                        name in {"physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1",
                        "physics:axis", "physics:lowerLimit", "physics:upperLimit", "physics:jointEnabled",
                        "physics:mass", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes",
                        "physics:rigidBodyEnabled", "physics:kinematicEnabled", "physxArticulation:enabledSelfCollisions"}):
                        attrs.append(attr)
                rels.extend(rel for rel in prim.GetRelationships() if
                            rel.GetName().startswith(("physics:body", "physxTendon", "physxMimic")))
            self._invariant_handles = attrs, rels, prims
        attrs, rels, prims = self._invariant_handles
        result = {str(p.GetPath()) + ":schemas": tuple(p.GetAppliedSchemas()) for p in prims}
        result.update({str(a.GetPath()): str(a.Get()) for a in attrs})
        result.update({str(r.GetPath()): tuple(map(str, r.GetTargets())) for r in rels})
        return result

    def _on_usd_change(self, notice, sender):
        for path in notice.GetResyncedPaths():
            if path.IsPrimPath() and (legacy._under(str(path), self.root) or legacy._under(self.root, str(path))):
                self._fail("mechanism_prim_or_ancestor_resynced_during_execution")

    def _prims(self):
        from pxr import Usd
        return Usd.PrimRange(self.stage.GetPrimAtPath(self.root))

    def _check_invariants(self):
        current = self._context.get_stage()
        if not current or current.GetRootLayer().identifier != self._stage_identifier:
            self._fail("stage_replaced_or_reset")
        if self._invariant_snapshot() != self._protected:
            self._fail("native_mass_joint_tendon_or_mimic_changed")
        if abs(float(array(self.views[self.paths["bob"]].get_masses()).ravel()[0]) - self.mass) >= self.MASS_TOL_KG:
            self._fail("same_bob_mass_not_preserved")
        for prim in self._prims():
            if any(str(s).startswith("PhysicsDriveAPI:") for s in prim.GetAppliedSchemas()):
                self._fail("active_mechanism_drive_present")

    def _allowed_pair(self, a, b, mode=None):
        if a != b and (a in self._dynamic_paths or b in self._dynamic_paths):
            if not (legacy._under(a, self.robot_root) or legacy._under(b, self.robot_root)):
                return frozenset((a, b)) in self._mech_adjacent
        return super()._allowed_pair(a, b, mode)

    def _bind_mechanism(self, expert):
        self._mech = expert.mechanism.system
        if len(self._mech) != 1:
            raise ValueError("Expected one native cable/reel articulation")
        self._mechanism_dof_paths = list(self._mech.dof_paths[0])
        self._mechanism_links = list(self._mech.link_paths[0])
        if set(self._mechanism_links) != set(self._mechanism_body_paths):
            raise ValueError("Native link inventory differs from complete enabled USD-body inventory")
        self._mech_indices = {k: self._mechanism_dof_paths.index(self.joints[k]) for k in ("wheel", "feed")}
        self._bob_link_index = self._mechanism_links.index(self.paths["bob"])
        self._force_indices = {p: self._mechanism_links.index(p) for p in self._mechanism_links}
        hook_joint = self._joint_for_child[self.paths["bob"]]
        if str(hook_joint.GetPath()) != self.cable_spec["bob_loadcell_joint"]:
            raise ValueError("Bob force sensor must be the agreed native fixed loadcell")
        if not hook_joint.GetPrim().IsA(self.UsdPhysics.FixedJoint):
            raise ValueError("Bob loadcell must be a real fixed joint")
        feed_mass = self._native_mass[self.cable_spec["feed_body"]]["mass_kg"]
        sr = rotation(self._body_state(self.paths["support"])[1])
        dr = rotation(self._body_state(self.paths["drum"])[1])
        prop = self._native_mass[self.paths["drum"]]
        frame = dr.as_matrix()  # Native inertia is already in rigid-body-prim axes.
        axis = (sr * self._wheel_frame0).apply(self._wheel_axis)
        equivalent = float(axis @ (frame @ prop["inertia_local"] @ frame.T) @ axis) + feed_mass * self.radius_reel**2
        self._reel_equivalent_I = equivalent
        from isaacsim.core.simulation_manager import SimulationManager as SM
        native = SM.get_physics_simulation_view().create_articulation_view(self.joints["anchor"])
        if native.count != 1:
            raise ValueError("Native tendon articulation count changed")
        actual_k = array(native.get_spatial_tendon_limit_stiffnesses()).ravel()
        actual_spring = array(native.get_spatial_tendon_stiffnesses()).ravel()
        actual_damping = array(native.get_spatial_tendon_dampings()).ravel()
        actual_offsets = array(native.get_spatial_tendon_offsets()).ravel()
        expected_k = np.broadcast_to(np.asarray(self.cable_spec["segment_limit_stiffness_N_m"], dtype=float), (len(self.node_paths) + 1,))
        if (len(actual_k) != len(expected_k) or not np.allclose(np.sort(actual_k), np.sort(expected_k), rtol=1e-7, atol=1e-7)
                or np.any(actual_spring != 0.) or np.any(actual_damping != 0.) or np.any(actual_offsets != 0.)):
            raise ValueError("Expected native upper-only, zero-root-spring, zero-damping tendons")
        self._native_tendon_properties = {"limit_stiffness_N_m": actual_k.tolist(),
            "root_stiffness_N_m": actual_spring.tolist(), "damping_N_s_m": actual_damping.tolist(), "offset_m": actual_offsets.tolist()}
        from pxr import PhysxSchema
        leaves = 0
        for prim in self._prims():
            for schema in prim.GetAppliedSchemas():
                if str(schema).startswith("PhysxTendonAttachmentLeafAPI:"):
                    leaf = PhysxSchema.PhysxTendonAttachmentLeafAPI(prim, str(schema).split(":", 1)[1])
                    if leaf.GetLowerLimitAttr().Get() != -float("inf"):
                        raise ValueError("Cable tendon must have no compression/lower length bound")
                    leaves += 1
        if leaves != len(self.node_paths) + 1:
            raise ValueError("Unexpected native cable tendon leaf count")
        if abs(equivalent - self.cable_spec["reel_I_total_kgm2"]) > 1e-9:
            raise ValueError("Actual native drum/feed equivalent inertia does not match the declared partition")

    def _support_fixed_helpers(self):
        fixed = set()
        for path in self._dynamic_paths:
            current, seen = path, set()
            while current != self.paths["support"]:
                if current in seen or current not in self._parent:
                    break
                seen.add(current)
                if not self._joint_for_child[current].GetPrim().IsA(self.UsdPhysics.FixedJoint):
                    break
                current = self._parent[current]
            else:
                fixed.add(path)
        return fixed

    def _groups(self):
        assigned = set()
        stationary = {self.paths["support"], *self._fixed_helpers}
        groups = []
        for endpoint, outgoing in zip(self.node_paths, self.out_paths):
            group = {outgoing}; p = endpoint
            while p not in stationary:
                group.add(p); p = self._parent[p]
            if group & assigned:
                raise ValueError("Line reference groups overlap")
            groups.append(group); assigned |= group
        bob_group = set(); p = self.paths["bob"]
        while p not in stationary:
            bob_group.add(p); p = self._parent[p]
        if bob_group & assigned:
            raise ValueError("Bob and line groups overlap")
        assigned |= bob_group
        excluded = {self.paths["drum"], self.cable_spec["feed_body"], *self._fixed_helpers}
        if self.cable_spec.get("feed_loadcell_body"):
            excluded.add(self.cable_spec["feed_loadcell_body"])
        if assigned | excluded != set(self._dynamic_paths):
            raise ValueError(("Unaccounted dynamic bodies in cable period reference", sorted(set(self._dynamic_paths) - assigned - excluded)))
        return groups, bob_group

    def _make_reference(self, state):
        groups, bob_group = self._groups()
        masses = [sum(self._native_mass[p]["mass_kg"] for p in group) for group in groups]
        bob_mass = sum(self._native_mass[p]["mass_kg"] for p in bob_group)
        normal = np.asarray(state["plane_normal"])
        body_I = 0.; p = self.paths["bob"]
        stationary = {self.paths["support"], *self._fixed_helpers}
        while p not in stationary:
            body_I += state["bodies_by_path"][p]["axis_inertia_kg_m2"]
            joint = self._joint_for_child[p]
            if joint.GetPrim().IsA(self.UsdPhysics.SphericalJoint):
                break
            p = self._parent[p]
        h = float(np.linalg.norm(self.hook_local - self._native_mass[self.paths["bob"]]["com_local_m"]))
        return CableReference(state["cable"]["segment_lengths_m"], masses, bob_mass, h, body_I,
                              state["effective_gravity_m_s2"])

    def _mechanism_state(self, expert, t):
        if self._mech is None:
            self._bind_mechanism(expert)
        q = array(self._mech.get_dof_positions()).ravel(); qv = array(self._mech.get_dof_velocities()).ravel()
        effort = array(self._mech.get_dof_efforts()).ravel()
        wi, fi = self._mech_indices["wheel"], self._mech_indices["feed"]
        sp, sq, sv, sw = self._body_state(self.paths["support"]); sr = rotation(sq)
        pivot_delta = sr.apply(self.pivot_local); pivot = sp + pivot_delta
        pivot_velocity = sv + np.cross(sw, pivot_delta)
        bp, bq, bv, bw = self._body_state(self.paths["bob"]); br = rotation(bq)
        bob_com = bp + br.apply(self._native_mass[self.paths["bob"]]["com_local_m"])
        hook = bp + br.apply(self.hook_local); hook_delta = hook - bob_com
        hook_velocity = bv + np.cross(bw, hook_delta)
        relative = bob_com - pivot; length = float(np.linalg.norm(relative))
        down = self.gravity / np.linalg.norm(self.gravity)
        if self._plane is None:
            horizontal = relative - down * (relative @ down)
            if np.linalg.norm(horizontal) < 1e-8:
                horizontal = sr.apply([-1., 0., 0.]); horizontal -= down * (horizontal @ down)
            lateral, normal, down = release_axes(horizontal + down, self.gravity)
        else:
            lateral, normal, down = self._plane
        g = float(np.linalg.norm(self.gravity))
        bodies, total_ke, total_pe = {}, 0., 0.
        for path in self._mechanism_body_paths:
            position, quat, v, w = self._body_state(path); prop = self._native_mass[path]; r = rotation(quat)
            com = position + r.apply(prop["com_local_m"])
            frame = r.as_matrix()  # Do not rotate by COM principal axes a second time.
            inertia = frame @ prop["inertia_local"] @ frame.T
            kinetic, potential = rigid_energy(prop["mass_kg"], inertia, com, v, w, self.gravity)
            bodies[path] = {"position_m": position.tolist(), "quaternion_wxyz": quat.tolist(),
                "com_world_m": com.tolist(), "velocity_m_s": v.tolist(), "angular_velocity_rad_s": w.tolist(),
                "mass_kg": prop["mass_kg"], "kinetic_j": kinetic, "gravity_potential_j": potential,
                "axis_inertia_kg_m2": float(normal @ inertia @ normal)}
            if path in self._dynamic_paths:
                total_ke += kinetic; total_pe += potential
            if path == self.paths["bob"]:
                bob_inertia = inertia
        points = np.vstack([pivot] + [self._body_state(p)[0] for p in self.node_paths] + [hook])
        edge = np.diff(points, axis=0); segment_lengths = np.linalg.norm(edge, axis=1)
        n = len(segment_lengths)
        rest = np.asarray(self.cable_spec.get("segment_restlengths_initial_m",
                           [self.cable_spec["material_L0_m"] / n] * n), dtype=float).copy()
        rest[0] += self.radius_reel * q[wi]
        strain = segment_lengths - rest
        stiffness = np.broadcast_to(np.asarray(self.cable_spec["segment_limit_stiffness_N_m"], dtype=float), (n,))
        elastic = float(.5 * np.sum(stiffness * np.maximum(strain, 0.)**2))
        tensions, raw_wrenches, tension, force_error = [], {}, None, None
        try:
            ff, tt = self._mech.get_link_incoming_joint_force(); ff, tt = array(ff)[0], array(tt)[0]
            def wrench(path):
                joint = self._joint_for_child[path]
                frame = rotation(self._body_state(path)[1]) * self._gf_rotation(joint.GetLocalRot1Attr().Get())
                i = self._force_indices[path]; world = frame.apply(ff[i])
                raw_wrenches[path] = {"force_child_joint_N": ff[i].tolist(), "torque_child_joint_Nm": tt[i].tolist(), "force_world_N": world.tolist()}
                return world, frame
            bob_force, _ = wrench(self.paths["bob"])
            tension = float(bob_force @ (-edge[-1] / segment_lengths[-1]))
            feed_cell = self.cable_spec.get("feed_loadcell_body")
            if feed_cell:
                feed_force, frame = wrench(feed_cell)
                tensions.append(-float(feed_force @ frame.apply([1., 0., 0.])))
            for i, path in enumerate(self.out_paths):
                force, _ = wrench(path)
                tensions.append(-float(force @ (edge[i + 1] / segment_lengths[i + 1])))
            if not feed_cell:
                tensions = [tension]
            if not np.isfinite([tension, *tensions]).all():
                raise ValueError("Nonfinite raw native loadcell tension")
        except Exception as exc:
            force_error = repr(exc); tension = None
        wheel_relative = (sr * self._wheel_frame0).inv() * (rotation(self._body_state(self.paths["drum"])[1]) * self._wheel_frame1)
        wrapped = float(wheel_relative.as_rotvec() @ self._wheel_axis)
        if self._wrapped_beta is None:
            self._pose_beta = float(q[wi])
        else:
            self._pose_beta += legacy._wrapped_increment(wrapped, self._wrapped_beta)
        self._wrapped_beta = wrapped
        detent = self.detent["amplitude_Nm"] / self.detent["count"] * (1 - math.cos(self.detent["count"] * q[wi]))
        expected = None
        if self.rows:
            old = self.rows[-1]["mechanism"]
            expected = -self.detent["amplitude_Nm"] * math.sin(self.detent["count"] * old["beta_joint_rad"]) - self.detent["damping_Nm_s_rad"] * old["beta_dot_rad_s"]
            remaining = effort.copy(); remaining[wi] = 0.
            if abs(effort[wi] - expected) > 1e-6 or np.max(np.abs(remaining)) > 1e-7:
                self._fail("mechanism_effort_exceeds_declared_passive_detent_only")
        spin = independent_spin_energy(bob_inertia, bw, hook_delta if np.linalg.norm(hook_delta) else [0, 0, 1], np.linalg.norm(hook_delta))
        tangent_velocity = bv - pivot_velocity - relative * float(relative @ (bv - pivot_velocity)) / length**2
        orbital_rate = float(np.linalg.norm(tangent_velocity)) / length
        return {"bodies_by_path": bodies, "bodies": {k: bodies[p] for k, p in self.paths.items()},
            "pivot_world_m": pivot.tolist(), "bob_com_world_m": bob_com.tolist(), "attachment_world_m": hook.tolist(),
            "attachment_velocity_m_s": hook_velocity.tolist(), "plane_normal": normal.tolist(), "lateral_axis": lateral.tolist(), "down_axis": down.tolist(),
            "effective_gravity_m_s2": g, "projection_m": float(relative @ lateral), "plane_offset_m": float(relative @ normal),
            "length_m": length, "angle_deg": inclination(relative, down), "orbital_rate_rad_s": orbital_rate,
            "beta_joint_rad": float(q[wi]), "beta_dot_rad_s": float(qv[wi]), "beta_body_unwrapped_rad": self._pose_beta,
            "beta_body_wrapped_rad": wrapped, "beta_joint_pose_disagreement_rad": float(q[wi] - self._pose_beta),
            "length_dot_readback_m_s": float(relative @ (bv - pivot_velocity) / length),
            "mimic_error_m": float(q[fi] - self.radius_reel * q[wi]), "joint_q": q.tolist(), "joint_velocity": qv.tolist(),
            "effort_readback": effort.tolist(), "expected_passive_effort_Nm": expected,
            "total_energy_j": total_ke + total_pe + elastic + detent, "kinetic_j": total_ke,
            "gravity_potential_j": total_pe, "detent_potential_j": detent, "elastic_energy_j": elastic,
            "bob_independent_spin_energy_j": spin, "bob_transverse_rotation_energy_j": max(0., .5 * float(bw @ bob_inertia @ bw) - spin),
            "line_tension_N": tension, "incoming_force_error": force_error, "raw_loadcell_wrenches": raw_wrenches,
            "linear_speed_m_s": float(np.linalg.norm(bv)), "angular_speed_rad_s": float(np.linalg.norm(bw)),
            "cable": {"node_positions_m": points.tolist(), "segment_lengths_m": segment_lengths.tolist(),
                "segment_restlengths_m": rest.tolist(), "segment_extension_m": strain.tolist(), "segment_tension_native_N": tensions,
                "arc_length_m": float(segment_lengths.sum()), "material_length_m": float(rest.sum()),
                "elastic_energy_j": elastic, "node_plane_offset_m": ((points - pivot) @ normal).tolist()}}

    def sample(self, expert):
        self._expert = expert; step = int(expert.steps); t = step * self.dt
        if step == self._last_step:
            return self.rows[-1]
        if self._last_step >= 0 and step != self._last_step + 1:
            self._fail("not_continuous_native_physics_sampling")
        if self._last_step < 0 and step != 0:
            self._fail("missing_step_zero_sample")
        self._consume_contacts(); self._check_invariants(); self._read_body_states()
        mechanism = self._mechanism_state(expert, t)
        if self._reference is None:
            self._reference = self._make_reference(mechanism)
        amplitude = self._reference.amplitude(math.radians(mechanism["angle_deg"]), mechanism["orbital_rate_rad_s"])
        hand_states = {p: self._body_state(p) for p in self.hands}
        robot = self._robot_state(expert, step)
        fixed_drift = {}
        for name, path in self.fixed_paths.items():
            p, q = self._body_state(path)[:2]; ip, iq = self._fixed_initial[name]
            fixed_drift[name] = {"translation_m": float(np.linalg.norm(p - ip)),
                "rotation_rad": float((rotation(q) * rotation(iq).inv()).magnitude()), "height_world_m": float(p[2])}
            if p[2] > self.metadata["laboratory"]["table_surface_z_m"] + 1e-6:
                self._fail("robot_mount_above_tabletop:" + name)
        for side, path in self.mounts.items():
            p, q = self._frame(path); ip, iq = self._mount_initial[side]
            fixed_drift["lift_" + side] = {"translation_m": float(np.linalg.norm(p - ip)),
                "rotation_rad": float((rotation(q) * rotation(iq).inv()).magnitude())}
            if p[2] > self.metadata["laboratory"]["table_surface_z_m"] + 1e-6:
                self._fail("robot_mount_above_tabletop:lift_" + side)
        p, q = self._body_state(self.paths["support"])[:2]; ip, iq = self._support_initial
        fixed_drift["support"] = {"translation_m": float(np.linalg.norm(p - ip)),
            "rotation_rad": float((rotation(q) * rotation(iq).inv()).magnitude())}
        for path, (ip, iq) in self._fixed_helper_initial.items():
            p, q = self._body_state(path)[:2]
            fixed_drift["mechanism_fixed:" + path] = {"translation_m": float(np.linalg.norm(p - ip)),
                "rotation_rad": float((rotation(q) * rotation(iq).inv()).magnitude())}
        for key, value in fixed_drift.items():
            if value["translation_m"] >= self.INVARIANT_LENGTH_TOL_M or value["rotation_rad"] >= self.FIXED_ROTATION_RAD:
                self._fail("fixed_mount_or_base_drift:" + key)
        for key, passed in robot["checks"].items():
            if not passed:
                self._fail("robot_hardware:" + key)
        if abs(mechanism["mimic_error_m"]) >= self.INVARIANT_LENGTH_TOL_M:
            self._fail("native_wheel_feed_coupling_error")
        if abs(mechanism["beta_joint_pose_disagreement_rad"]) * self.radius_reel >= self.INVARIANT_LENGTH_TOL_M:
            self._fail("actual_wheel_pose_disagrees_with_joint_rotation")
        tensions = mechanism["cable"]["segment_tension_native_N"]
        if mechanism["line_tension_N"] is None or len(tensions) != len(self.node_paths) + 1:
            self._fail("missing_native_cable_loadcell_data")
        elif min([mechanism["line_tension_N"], *tensions]) < -self.TENSION_NUMERIC_N:
            self._fail("native_cable_loadcell_compression")
        bob_grasping_hands = tuple(side for side in self.bob_hands if self._bilateral("bob", side, t))
        for side in self.bob_hands:
            if step > 0 and self._bilateral("bob", side, t, recent=True):
                self._bob_contact_s[side] += self.dt
            else:
                self._bob_contact_s[side] = 0.
        grasp_duration_s = max(self._bob_contact_s[side] for side in bob_grasping_hands) if bob_grasping_hands else 0.
        row = {"step": step, "time_s": t, "phase": str(expert.phase), "validator_mode": self.mode,
            "mechanism": mechanism, "robot": robot, "fixed_drift": fixed_drift,
            "hands": {p: {"position_m": s[0].tolist(), "quaternion_wxyz": s[1].tolist(),
                "velocity_m_s": s[2].tolist(), "angular_velocity_rad_s": s[3].tolist()} for p, s in hand_states.items()},
            "hand_sweep_clearance_m": self._clearances(mechanism, hand_states),
            "swing_energy_amplitude_deg": amplitude,
            "bob_grasping_hands": bob_grasping_hands,
            "bob_bilateral_current": bool(bob_grasping_hands),
            "bob_continuous_grasp_s": grasp_duration_s,
            "bob_bilateral_recent": any(self._bilateral("bob", side, t, recent=True) for side in self.bob_hands),
            "wheel_bilateral_current": any(self._bilateral("drum", side, t) for side in self.wheel_hands),
            "wheel_bilateral_recent": any(self._bilateral("drum", side, t, recent=True) for side in self.wheel_hands)}
        if self.initial is None:
            self.initial = copy.deepcopy(row)
        self._calibrate_tension(row)
        if self.mode == "short_preparation":
            self._track_grasp(0, row)
        elif self.mode == "long_preparation":
            self._track_grasp(1, row)
        for i in range(2):
            self._track_measurement(i, row)
        self._track_capture_and_adjustment(row)
        if (self.mode == "adjusting" and tensions
                and self.adjustment.get("reel_motion_started_s", 0) is not None):
            previous = self.adjustment["min_tension_N"]
            self.adjustment["min_tension_N"] = min(tensions if previous is None else [previous, *tensions])
        self.rows.append(row); self._last_step = step
        return row

    def _calibrate_tension(self, row):
        super()._calibrate_tension(row)
        if self.tension_calibration["verified"]:
            self.tension_calibration.update(sign="Positive incoming Bob force along actual final segment toward its preceding point",
                coordinate="BobLoadcell child joint frame, actual body pose and localRot1 transformed once")

    def _rest_checks(self, state):
        return {
            "COM_speed_below_rest_limit": state["linear_speed_m_s"] < self.REST_SPEED_M_S,
            "orbital_rate_below_rest_limit": state["orbital_rate_rad_s"] < self.REST_OMEGA_RAD_S,
            "attachment_point_speed_below_rest_limit": float(np.linalg.norm(state["attachment_velocity_m_s"])) < self.REST_SPEED_M_S,
        }

    def _release_rest_checks(self, state):
        checks = self._rest_checks(state)
        if not self.require_release_attachment_rest:
            del checks["attachment_point_speed_below_rest_limit"]
        return checks

    def _track_grasp(self, index, row):
        trial = self.trials[index]; state = row["mechanism"]
        if trial["opening"] is not None or not row["bob_bilateral_current"]:
            return
        captured = {"time_s": row["time_s"], "step": row["step"], "mechanism": copy.deepcopy(state)}
        if trial["first_grasp"] is None:
            trial["first_grasp"] = captured
        duration = row["bob_continuous_grasp_s"]
        trial["bilateral_contact_s"] = max(trial["bilateral_contact_s"], duration)
        angle = abs(state["angle_deg"])
        trial["held_angle_min_deg"] = angle if trial["held_angle_min_deg"] is None else min(trial["held_angle_min_deg"], angle)
        trial["held_angle_max_deg"] = angle if trial["held_angle_max_deg"] is None else max(trial["held_angle_max_deg"], angle)
        length_matches = (
            self.relative_error_tolerance is None
            or self.allows_length_error(abs(state["length_m"]-self.lengths[index]), self.lengths[index])
        )
        if (duration + 1e-12 >= self.MIN_BILATERAL_S and length_matches
                and abs(angle-self.ANGLE_DEG) <= self.ANGLE_TOL_DEG
                and all(self._release_rest_checks(state).values())):
            trial["hold"] = captured

    def begin_adjustment(self, expert, *, require_vertical=True, wait_for_rotation=False):
        row = self.sample(expert); state = row["mechanism"]
        if self.mode != "capture" or self.capture is None or self.adjustment is not None:
            raise RuntimeError("Adjustment must follow the closed short measurement and physical capture")
        duration = row["bob_continuous_grasp_s"]
        checks = {"captured_with_two_real_fingers": self.capture["first_bilateral_contact"] is not None,
                  "capture_contact_at_least_50ms": duration + 1e-12 >= self.MIN_BILATERAL_S,
                  "ball_still_held": row["bob_bilateral_recent"],
                  "ball_near_vertical": abs(state["angle_deg"]) <= 1.,
                  "ball_translation_stopped": state["linear_speed_m_s"] < self.REST_SPEED_M_S,
                  "ball_orbital_motion_stopped": state["orbital_rate_rad_s"] < self.REST_OMEGA_RAD_S,
                  "attachment_point_translation_stopped": float(np.linalg.norm(state["attachment_velocity_m_s"])) < self.REST_SPEED_M_S,
                  "actual_short_length": self.allows_length_error(abs(state["length_m"]-self.lengths[0]), self.lengths[0])}
        if not require_vertical:
            del checks["ball_near_vertical"]
        if not all(checks.values()):
            raise RuntimeError("Actual capture/braking not ready: "+", ".join(k for k, v in checks.items() if not v))
        self.capture["bilateral_contact_s"] = duration
        self.capture["braked"] = copy.deepcopy(state)
        self.adjustment = {"start_s": row["time_s"], "start": copy.deepcopy(state), "start_checks": checks,
                           "end_s": None, "end": None, "end_checks": None,
                           "sample_count": 0, "held_samples": 0, "max_hold_gap_s": 0., "_gap_s": 0.,
                           "wheel_bilateral_s": 0., "wheel_rotation_during_bilateral_rad": 0.,
                           "wheel_total_angular_travel_rad": 0., "max_abs_ball_angle_deg": abs(state["angle_deg"]),
                           "min_tension_N": None, "missing_tension_samples": 0}
        if wait_for_rotation:
            self.adjustment["reel_motion_started_s"] = None
        self.mode = "adjusting"
        self.events.append({"event": "begin_adjustment", "time_s": row["time_s"]})
        return copy.deepcopy(self.adjustment)

    def _track_measurement(self, index, row):
        super()._track_measurement(index, row)
        trial = self.trials[index]
        if trial["free_start"] is not None and trial["closed_s"] is None:
            # The legacy accumulator is relative to free_start. Keep a separate
            # absolute accumulator about the actual release plane, then replace it.
            absolute = max(trial.get("_release_plane_abs_max_m", 0.), abs(row["mechanism"]["plane_offset_m"]))
            trial["_release_plane_abs_max_m"] = absolute
            trial["max_plane_drift_m"] = absolute

    def begin_release(self, group, expert, *, retry=False):
        group = int(group)
        prefix = "short" if group == 0 else "long"
        modes = {prefix + "_opening", prefix + "_free"} if retry else {prefix + "_preparation"}
        if group not in (0, 1) or self.mode not in modes:
            raise RuntimeError("Release violates the continuous two-length experiment order")
        row = self.sample(expert); state = row["mechanism"]
        if retry:
            previous = self.trials[group]
            hold = {"time_s": row["time_s"], "step": row["step"], "mechanism": copy.deepcopy(state)}
            self.trials[group] = self._empty_trial(group)
            self.trials[group].update(first_grasp=previous["first_grasp"], hold=hold,
                                      bilateral_contact_s=row["bob_continuous_grasp_s"],
                                      held_angle_max_deg=abs(state["angle_deg"]))
        elif self.trials[group]["opening"] is not None:
            raise RuntimeError("This measurement already has a release")
        relative = np.asarray(state["bob_com_world_m"]) - state["pivot_world_m"]
        self._plane = release_axes(relative, self.gravity)
        lateral, normal, down = self._plane
        state.update(lateral_axis=lateral.tolist(), plane_normal=normal.tolist(), down_axis=down.tolist(),
                     projection_m=float(relative @ lateral), plane_offset_m=float(relative @ normal))
        self._reference = self._make_reference(state); self._references[group] = self._reference
        row["swing_energy_amplitude_deg"] = self._reference.amplitude(math.radians(state["angle_deg"]), state["orbital_rate_rad_s"])
        row["hand_sweep_clearance_m"] = self._clearances(state, {p: self._body_state(p) for p in self.hands})
        trial = self.trials[group]; trial["opening"] = copy.deepcopy(row); trial["_side"] = 1.
        potential = self._reference.state(self._reference.coordinate(math.radians(state["angle_deg"])))[0]
        trial["energy_datum_j"] = state["total_energy_j"] - state["kinetic_j"] - state["elastic_energy_j"] - state["detent_potential_j"] - potential
        trial["release_plane"] = {"lateral": lateral.tolist(), "normal": normal.tolist(), "down": down.tolist()}
        trial["period_reference"] = self._reference.summary()
        self.mode = "short_opening" if group == 0 else "long_opening"
        self.events.append({"event": "begin_release", "group": group, "time_s": row["time_s"]})
        return copy.deepcopy(trial["opening"])

    def _trial_result(self, index):
        trial = self.trials[index]
        opening = trial["opening"]; state = None if opening is None else opening["mechanism"]
        free = trial["free_start"]; fs = None if free is None else free["mechanism"]
        times = np.array([c["time_s"] for c in trial["crossings"]]); periods = np.diff(times)
        complete = len(times) == 11 and bool(np.all(periods > 0))
        period = float(periods.mean()) if complete else None
        cv = float(periods.std() / periods.mean()) if complete else None
        mean_length = trial["length_sum_m"] / trial["free_samples"] if trial["free_samples"] else None
        free_amplitude = None if free is None else free["swing_energy_amplitude_deg"]
        opening_amplitude = None if opening is None else opening["swing_energy_amplitude_deg"]
        theory = (self._references[index].period(math.radians(free_amplitude))
                  if free_amplitude is not None and index in self._references else None)
        error = abs(period - theory) / theory if period is not None and theory is not None else None
        statistics = {"growth_fraction": None, "span_fraction": None, "phase_energy_j": []}
        if opening is not None:
            statistics = legacy._energy_statistics([c["total_energy_j"] for c in trial["crossings"]], state["total_energy_j"], trial["energy_datum_j"])
        first, hold = trial["first_grasp"], trial["hold"]
        opening_rest = {} if state is None else self._release_rest_checks(state)
        checks = {"opening_registered": opening is not None,
            "same_bob_grasped_with_both_fingers": trial["bilateral_contact_s"] + 1e-12 >= self.MIN_BILATERAL_S,
            "held_motion_started_near_zero": bool(first is not None and first["mechanism"]["angle_deg"] <= 1.),
            "actual_held_motion_reached_30deg": trial["held_angle_max_deg"] is not None and trial["held_angle_max_deg"] >= self.ANGLE_DEG - self.ANGLE_TOL_DEG,
            "measured_stationary_hold_precedes_opening": bool(hold is not None and opening is not None and opening["time_s"] - hold["time_s"] <= self.dt + 1e-12),
            "opening_3d_inclination_within_tolerance": bool(state is not None and abs(state["angle_deg"] - self.ANGLE_DEG) <= self.ANGLE_TOL_DEG),
            "opening_actual_COM_length_matches_group": bool(state is not None and self.allows_length_error(abs(state["length_m"]-self.lengths[index]), self.lengths[index])),
            "opening_translation_nearly_stationary": bool(opening_rest.get("COM_speed_below_rest_limit", False)),
            "opening_orbital_motion_nearly_stationary": bool(opening_rest.get("orbital_rate_below_rest_limit", False)),
            "opening_orbital_amplitude_matches_30deg": (opening_amplitude is not None
                and abs(opening_amplitude - self.ANGLE_DEG) <= self.ANGLE_TOL_DEG),
            "hands_clear_full_sweep_before_timing": bool(free is not None and min(free["hand_sweep_clearance_m"].values()) >= self.WITHDRAW_M),
            "eleven_same_direction_crossings_for_ten_periods": bool(complete),
            "independently_closed_measurement_window": trial["closed_s"] is not None,
            "no_bob_contact_during_this_free_window": not trial["free_contact_indices"],
            "actual_free_COM_length_within_tolerance": free is not None and self.allows_length_error(trial["max_nominal_length_error_m"], self.lengths[index]),
            "COM_length_drift_within_tolerance": free is not None and self.allows_length_error(trial["max_length_drift_m"], self.lengths[index]),
            "actual_release_plane_excursion_within_tolerance": free is not None and trial["max_plane_drift_m"] <= self.plane_limit_m(index),
            "period_error_within_tolerance": error is not None and self._within_error(error, self.PERIOD_ERROR),
            "period_cv_within_tolerance": cv is not None and self._within_error(cv, self.PERIOD_CV),
            "same_phase_energy_growth_within_tolerance": statistics["growth_fraction"] is not None and statistics["growth_fraction"] <= self.ENERGY_GROWTH,
            "same_phase_energy_span_within_tolerance": statistics["span_fraction"] is not None and self._within_error(statistics["span_fraction"], self.ENERGY_SPAN),
            "free_orbital_amplitude_within_tolerance": (
                free is not None and trial["unresolved_amplitude_samples"] == 0
                and trial["equivalent_amplitude_min_deg"] is not None
                and trial["equivalent_amplitude_min_deg"] >= self.ANGLE_DEG - self.ANGLE_TOL_DEG
                and trial["equivalent_amplitude_max_deg"] <= self.ANGLE_DEG + self.ANGLE_TOL_DEG)}
        if index == 1 and self.relative_error_tolerance is not None:
            short = self.trials[0]["opening"]
            checks["matched_actual_release_angles"] = bool(
                short is not None and state is not None
                and abs(short["mechanism"]["angle_deg"] - state["angle_deg"]) <= self.ANGLE_TOL_DEG)
        if self.require_release_attachment_rest:
            checks["opening_attachment_point_nearly_stationary"] = bool(
                opening_rest.get("attachment_point_speed_below_rest_limit", False))
        result = {k: copy.deepcopy(v) for k, v in trial.items() if not k.startswith("_")}
        result.update(nominal_length_m=self.lengths[index], actual_mean_length_m=mean_length, release_plane_limit_m=self.plane_limit_m(index),
            individual_periods_s=periods.tolist(), period_mean_s=period, period_cv=cv, model_period_s=theory,
            period_relative_error=error, same_phase_energy=statistics, checks=checks, success=bool(all(checks.values())))
        return result

    def finish(self, expert):
        result = super().finish(expert)
        checks = result["checks"]
        checks["all_native_physics_samples_and_invariants_and_hardware"] = checks.pop("all_240Hz_samples_and_invariants_and_hardware")
        result["failed"] = [name.replace("all_240Hz_samples_and_invariants_and_hardware", "all_native_physics_samples_and_invariants_and_hardware") for name in result["failed"]]
        if self.relative_error_tolerance is not None:
            limits = result["limits"]
            del limits["length_m"]
            limits["relative_error_tolerance"] = self.relative_error_tolerance
            limits["length_tolerance_by_group_m"] = [self.length_tolerance_m(length) for length in self.lengths]
            limits["length_change_tolerance_m"] = self.length_tolerance_m(self.lengths[1] - self.lengths[0])
        result["limits"]["physics_hz"] = 1 / self.dt
        result["limits"]["side_excursion_fraction_of_nominal_30deg_horizontal_amplitude"] = self.SIDE_EXCURSION_FRACTION
        result["limits"]["release_plane_max_abs_offset_by_group_m"] = [
            {"group": i, "nominal_length_m": length, "limit_m": self.plane_limit_m(i)}
            for i, length in enumerate(self.lengths)]
        result["model"] = "Native 3D upper-only segmented tensile cable; actual hook, masses and finite-amplitude low-mode reference"
        result["energy_method"] = "Individual native dynamic links counted once: full translational/rotational KE + gravity + unilateral elastic + passive detent. Bob independent twist and transverse mode are separate; spin is not inferred as orbital amplitude."
        result["reference_approximations"] = ["Low-mode nonlinear path reference, not a planar physical constraint or a full multimode nonlinear solution", "Tiny Cartesian helper masses lumped only in analytical reference; complete native KE/PE remain in measured total", "Native Feed translational KE and partitioned Drum rotational KE are counted individually; equivalent reel inertia is never added again"]
        result["native_dynamic_body_paths"] = list(self._dynamic_paths)
        result["support_fixed_helper_paths"] = sorted(self._fixed_helpers)
        result["native_reel_equivalent_I_kg_m2"] = getattr(self, "_reel_equivalent_I", None)
        result["native_tendon_properties"] = getattr(self, "_native_tendon_properties", None)
        hook_limit = self.REST_SPEED_M_S if self.require_release_attachment_rest else None
        result["release_rest_semantics"] = (
            "Actual state immediately before opening; limits apply to COM speed and orbital rate. "
            + ("The hook-point speed limit also applies." if hook_limit is not None else
               "Hook-point velocity is recorded for diagnosis.")
        )
        result["capture_braked_semantics"] = "Actual captured state before adjustment uses COM, orbital and hook-point rest limits; full body kinetic energy includes intrinsic sphere rotation."
        result["limits"].update(rest_COM_speed_m_s=self.REST_SPEED_M_S,
            rest_orbital_rate_rad_s=self.REST_OMEGA_RAD_S, rest_attachment_point_speed_m_s=self.REST_SPEED_M_S,
            release_attachment_point_speed_limit_m_s=hook_limit)
        if all(t["opening"] is not None for t in self.trials):
            normals = [np.array(t["release_plane"]["normal"]) for t in self.trials]
            result["release_plane_normal_difference_deg"] = math.degrees(math.acos(float(np.clip(abs(normals[0] @ normals[1]), -1., 1.))))
        return result
