"""Independent240Hz validation of one real-reel pendulum and one dual-Panda robot.

Event order: sample(step0), begin_release(0), close_measurement(0),
begin_adjustment, end_adjustment, begin_release(1), close_measurement(1), finish.
Every motion/contact/measurement criterion comes from physics readback. This
module never sets poses, joint states, frames, offsets, drives, or applied forces.
"""
from collections import deque
import copy
import math
import numpy as np
from scipy.special import ellipk
from scipy.spatial.transform import Rotation


def _array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=float)


def _incoming_wrench(values, link_index):
    """Isaac6.2 returns(force,torque), each(batch,links,3), in child joint frames."""
    forces, torques = (_array(value) for value in values)
    if (forces.ndim != 3 or forces.shape != torques.shape
            or forces.shape[0] != 1 or forces.shape[2] != 3):
        raise ValueError("Expected separate force/torque arrays with shape(1,links,3)")
    if not 0 <= link_index < forces.shape[1]:
        raise IndexError("Incoming-wrench link index is outside the actual articulation")
    return forces[0, link_index].copy(), torques[0, link_index].copy()


def _rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q, dtype=float), -1))


def _under(path, root):
    return path == root or path.startswith(root+"/")


def _state(view):
    p, q = view.get_world_poses(); v, w = view.get_velocities()
    return tuple(_array(value).reshape(-1, size)[0] for value, size in [(p, 3), (q, 4), (v, 3), (w, 3)])


def _distance(a, b):
    return float(np.linalg.norm(np.maximum(np.maximum(a[0]-b[1], b[0]-a[1]), 0.)))


def _wrapped_increment(current, previous):
    return float((current-previous+math.pi) % (2*math.pi)-math.pi)


def _crossing(previous, current, side):
    a, b = side*previous["projection_m"], side*current["projection_m"]
    if a > 0 >= b:
        f = a/(a-b)
        return {"time_s": previous["time_s"]+f*(current["time_s"]-previous["time_s"]),
                "total_energy_j": previous["total_energy_j"]+f*(current["total_energy_j"]-previous["total_energy_j"]),
                "interpolation_fraction": f}
    return None


def _energy_statistics(phase_energies, opening_energy, fixed_datum):
    values = np.asarray(phase_energies, dtype=float)-fixed_datum
    opening = opening_energy-fixed_datum
    if len(values) != 11 or opening <= 0 or np.any(values <= 0):
        return {"growth_fraction": None, "span_fraction": None, "phase_energy_j": values.tolist()}
    return {"growth_fraction": float((values.max()-opening)/opening),
            "span_fraction": float((values.max()-values.min())/values.min()),
            "phase_energy_j": values.tolist()}


class Validator:
    DT = 1/240
    ANGLE_DEG = 30.
    ANGLE_TOL_DEG = 1.
    LENGTH_TOL_M = .0005
    relative_error_tolerance = None
    INVARIANT_LENGTH_TOL_M = .0001
    MASS_TOL_KG = 1e-8
    REST_SPEED_M_S = .015
    REST_OMEGA_RAD_S = .05
    CONTACT_MEMORY_S = .0125
    MIN_BILATERAL_S = .05
    HOLD_MAX_GAP_S = .05
    HOLD_MIN_COVERAGE = .90
    STABILITY_WINDOW_S = .20
    WITHDRAW_M = .020
    TENSION_NUMERIC_N = .001
    PERIOD_ERROR = .02
    PERIOD_CV = .01
    ENERGY_GROWTH = .01
    ENERGY_SPAN = .02
    FIXED_ROTATION_RAD = .0001
    VELOCITY_LIMITS = np.array([2.175]*4+[2.61]*3)
    ACCELERATION_LIMITS = np.array([15., 7.5, 10., 12.5, 15., 20., 20.])

    def __init__(self, stage, metadata):
        import omni.usd, omni.physx
        from pxr import Usd, UsdGeom, UsdPhysics, PhysicsSchemaTools, Tf
        from isaacsim.core.experimental.prims import RigidPrim
        self.stage, self.metadata = stage, metadata
        self.UsdGeom, self.UsdPhysics = UsdGeom, UsdPhysics
        self._context, self._decode = omni.usd.get_context(), PhysicsSchemaTools.intToSdfPath
        self._stage_identifier = stage.GetRootLayer().identifier
        self.dt = 1/float(metadata.get("physics_hz", 240))
        if abs(self.dt-self.DT) > 1e-12:
            raise ValueError("Validator requires240Hz physical sampling")
        p = metadata["pendulum"]; self.root = p["root"]
        self.paths = {key: p[key] for key in ("bob", "support", "drum", "rotor")}
        self.joints = dict(p["joints"])
        self.lengths = [float(v) for v in metadata["groups"]]
        if len(self.lengths) != 2 or not self.lengths[1] > self.lengths[0]:
            raise ValueError("Two ordered lengths for the same prepared pendulum are required")
        self.line_per_turn = float(p["length_per_turn_m"])
        self.radius_reel = self.line_per_turn/(2*math.pi)
        self.robot_root = metadata["robot"]["root"]
        self.arms = metadata["robot"]["arms"]
        self.roles = metadata["roles"]
        self.bob_arm, self.wheel_arm = self.roles["bob_arm"], self.roles["wheel_arm"]
        self.bob_hands, self.wheel_hands = (self.bob_arm,), (self.wheel_arm,)
        if self.bob_arm == self.wheel_arm or set(self.arms) != {"left", "right"}:
            raise ValueError("One coherent dual-arm robot with distinct physical roles is required")
        self.fingers = {side: list(arm["fingers"]) for side, arm in self.arms.items()}
        self.hands = [path for side in ("left", "right") for path in [self.arms[side]["hand"], *self.fingers[side]]]
        self.views = {}
        fixed = {"arm_base_"+side: self.arms[side]["base"] for side in self.arms}
        if metadata["robot"].get("base"):
            fixed["robot_base"] = metadata["robot"]["base"]
        self.fixed_paths = fixed
        for path in set(self.paths.values()) | set(self.hands) | set(fixed.values()):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError("Expected existing rigid body: "+path)
            self.views[path] = RigidPrim(path)
        self._body_view = RigidPrim(sorted(self.views))
        self._body_paths = tuple(self._body_view.paths)
        self._body_indices = {path: index for index, path in enumerate(self._body_paths)}
        if len(self._body_indices) != len(self._body_paths) or set(self._body_paths) != set(self.views):
            raise ValueError("Batch rigid-body paths must match all unique individual views")
        self._body_states = None
        self.mass_properties = {}
        for name, path in self.paths.items():
            view = self.views[path]
            com, orientation = view.get_coms()
            self.mass_properties[name] = {"mass_kg": float(_array(view.get_masses()).ravel()[0]),
                                         "com_local_m": _array(com).reshape(-1, 3)[0],
                                         "com_rotation": _rotation(_array(orientation).reshape(-1, 4)[0]),
                                         "inertia_local": _array(view.get_inertias()).reshape(-1, 3, 3)[0]}
        self.mass = self.mass_properties["bob"]["mass_kg"]
        if self.mass <= 0:
            raise ValueError("Invalid actual Bob mass")
        colliders = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(self.paths["bob"]))
                     if prim.IsA(UsdGeom.Sphere) and prim.HasAPI(UsdPhysics.CollisionAPI)]
        if len(colliders) != 1:
            raise ValueError("Need one actual analytic Bob sphere collider")
        self.bob_radius = float(UsdGeom.Sphere(colliders[0]).GetRadiusAttr().Get())
        self.swing_joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(self.joints["swing"]))
        self.wheel_joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(self.joints["wheel"]))
        self.length_joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(self.joints["length"]))
        self.pivot_local = np.asarray(self.swing_joint.GetLocalPos0Attr().Get(), dtype=float)
        self._swing_frame_rotation = self._gf_rotation(self.swing_joint.GetLocalRot0Attr().Get())
        self._wheel_frame0 = self._gf_rotation(self.wheel_joint.GetLocalRot0Attr().Get())
        self._wheel_frame1 = self._gf_rotation(self.wheel_joint.GetLocalRot1Attr().Get())
        self._length_frame1 = self._gf_rotation(self.length_joint.GetLocalRot1Attr().Get())
        self._swing_axis = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[self.swing_joint.GetAxisAttr().Get()]]
        self._wheel_axis = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[self.wheel_joint.GetAxisAttr().Get()]]
        self.gravity = None
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                scene = UsdPhysics.Scene(prim); direction = np.asarray(scene.GetGravityDirectionAttr().Get(), dtype=float)
                self.gravity = direction/np.linalg.norm(direction)*float(scene.GetGravityMagnitudeAttr().Get()); break
        if self.gravity is None or not np.all(np.isfinite(self.gravity)):
            raise ValueError("Finite physical gravity is required")
        self.detent = {"amplitude_Nm": float(stage.GetPrimAtPath(self.root).GetAttribute("pendulum:detentAmplitudeNm").Get()),
                       "count": int(stage.GetPrimAtPath(self.root).GetAttribute("pendulum:detentCountPerTurnEstimate").Get()),
                       "damping_Nm_s_rad": float(stage.GetPrimAtPath(self.root).GetAttribute("pendulum:detentViscousDampingNmSPerRad").Get())}
        self.mounts = dict(metadata["lift"]["mounts"])
        self.lift_root = metadata["lift"]["root"]
        self._fixed_initial = {name: _state(self.views[path])[:2] for name, path in fixed.items()}
        self._mount_initial = {side: self._frame(path) for side, path in self.mounts.items()}
        self._support_initial = _state(self.views[self.paths["support"]])[:2]
        self._adjacent = set()
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.robot_root)):
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                if a and b and joint.GetJointEnabledAttr().Get() is not False:
                    def rigid_ancestor(path):
                        node = stage.GetPrimAtPath(path)
                        while node and not node.HasAPI(UsdPhysics.RigidBodyAPI):
                            node = node.GetParent()
                        return str(node.GetPath()) if node else str(path)
                    self._adjacent.add(frozenset((rigid_ancestor(a[0]), rigid_ancestor(b[0]))))
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"], False, True)
        self._hand_corners = {}
        for path in self.hands:
            box = bounds.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
            if box.IsEmpty():
                raise ValueError("No actual hand/finger bounds: "+path)
            position, quaternion, _, _ = _state(self.views[path])
            self._hand_corners[path] = _rotation(quaternion).inv().apply(np.asarray([box.GetCorner(j) for j in range(8)], dtype=float)-position)
        self._init_history()
        self.trials = [self._empty_trial(i) for i in range(2)]
        self.adjustment = None; self.capture = None
        self.initial = None; self.mode = "short_preparation"
        self._expert = None; self._last_step = -1; self._cursor = 0; self._touch = {}
        self._mech = None; self._robot_indices = None; self._pose_beta = None; self._wrapped_beta = None
        self._protected = self._invariant_snapshot()
        self.tension_calibration = {"verified": False, "source": "Articulation.get_link_incoming_joint_force, Bob child-side incoming joint frame", "samples": []}
        self._subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
        self._notice = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._on_usd_change, stage)

    def _row_window_size(self):
        return max(16, round(self.STABILITY_WINDOW_S / self.dt) + 8)

    def _init_history(self):
        self.rows = deque(maxlen=self._row_window_size())
        self.contacts = deque(maxlen=64)
        self._pending_contacts = []
        self._contact_count = 0
        self._max_velocity = {}
        self._max_acceleration = {}
        self.failures = []
        self.unexpected_contacts, self.contact_errors, self.events = [], [], []

    def _record_arm_extrema(self, row):
        if self._robot_indices is None:
            return
        velocity = np.asarray(row["robot"]["velocity"])
        acceleration = None if row["robot"]["acceleration"] is None else np.asarray(row["robot"]["acceleration"])
        for side, indices in self._robot_indices.items():
            v = np.abs(velocity[indices["arm"]])
            prev_v = self._max_velocity.get(side)
            self._max_velocity[side] = v if prev_v is None else np.maximum(prev_v, v)
            if acceleration is not None:
                a = np.abs(acceleration[indices["arm"]])
                prev_a = self._max_acceleration.get(side)
                self._max_acceleration[side] = a if prev_a is None else np.maximum(prev_a, a)

    @staticmethod
    def _gf_rotation(q):
        return _rotation([q.GetReal(), *q.GetImaginary()])

    def _frame(self, path):
        matrix = self.UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
        q = matrix.ExtractRotationQuat()
        return np.asarray(matrix.ExtractTranslation(), dtype=float), np.array([q.GetReal(), *q.GetImaginary()])

    @staticmethod
    def _empty_trial(index):
        return {"index": index, "opening": None, "hold": None, "first_grasp": None,
                "bilateral_contact_s": 0., "held_angle_min_deg": None, "held_angle_max_deg": None,
                "free_start": None, "closed_s": None, "completed_s": None, "crossings": [],
                "free_contact_indices": [], "max_length_drift_m": 0., "max_nominal_length_error_m": 0., "max_plane_drift_m": 0.,
                "length_sum_m": 0., "free_samples": 0, "raw_energy_min_j": None, "raw_energy_max_j": None,
                "equivalent_amplitude_min_deg": None, "equivalent_amplitude_max_deg": None,
                "unresolved_amplitude_samples": 0,
                "_previous": None, "_side": None, "energy_datum_j": None}

    def _invariant_snapshot(self):
        snapshot = {}
        attrs = ("physics:localPos0", "physics:localPos1", "physics:localRot0", "physics:localRot1",
                 "physics:axis", "physics:lowerLimit", "physics:upperLimit", "physics:jointEnabled",
                 "physxMimicJoint:rotY:gearing", "physxMimicJoint:rotY:offset",
                 "physxMimicJoint:rotY:referenceJointAxis", "physxMimicJoint:rotY:naturalFrequency",
                 "physxMimicJoint:rotY:dampingRatio")
        for path in self.joints.values():
            prim = self.stage.GetPrimAtPath(path)
            snapshot[path+":schemas"] = tuple(prim.GetAppliedSchemas())
            for name in attrs:
                snapshot[path+":"+name] = str(prim.GetAttribute(name).Get())
            for name in ("physics:body0", "physics:body1", "physxMimicJoint:rotY:referenceJoint"):
                snapshot[path+":"+name] = tuple(str(x) for x in prim.GetRelationship(name).GetTargets())
        for path in self.paths.values():
            prim = self.stage.GetPrimAtPath(path)
            for name in ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia", "physics:principalAxes",
                         "physics:rigidBodyEnabled", "physics:kinematicEnabled"):
                snapshot[path+":"+name] = str(prim.GetAttribute(name).Get())
        for name in ("pendulum:detentAmplitudeNm", "pendulum:detentCountPerTurnEstimate",
                     "pendulum:detentViscousDampingNmSPerRad", "pendulum:linePerWheelTurn"):
            snapshot[self.root+":"+name] = str(self.stage.GetPrimAtPath(self.root).GetAttribute(name).Get())
        return snapshot

    def _on_usd_change(self, notice, sender):
        for path in notice.GetResyncedPaths():
            if path.IsPrimPath() and any(_under(str(path), body) or _under(body, str(path)) for body in self.paths.values()):
                self._fail("mechanism_body_or_ancestor_resynced_during_execution")

    def _fail(self, reason):
        if reason not in self.failures:
            self.failures.append(reason)

    def _on_contact(self, headers, data):
        try:
            step = int(self._expert.steps+1) if self._expert is not None else max(0, self._last_step+1)
            for header in headers:
                a, b = str(self._decode(header.actor0)), str(self._decode(header.actor1))
                if not any(_under(path, self.root) or _under(path, self.robot_root) for path in (a, b)):
                    continue
                points, magnitude = [], 0.
                for i in range(header.contact_data_offset, header.contact_data_offset+header.num_contact_data):
                    item = data[i]; impulse = np.asarray(item.impulse, dtype=float)
                    point = {"impulse_Ns": impulse.tolist()}; magnitude += float(np.linalg.norm(impulse))
                    for source, target in [("position", "position_m"), ("normal", "normal"), ("separation", "separation_m")]:
                        if hasattr(item, source):
                            value = getattr(item, source)
                            point[target] = float(value) if np.isscalar(value) else np.asarray(value, dtype=float).tolist()
                    points.append(point)
                self._pending_contacts.append({"step": step, "time_s": step*self.dt,
                                               "phase": str(self._expert.phase) if self._expert is not None else "before_step0",
                                               "validator_mode": self.mode, "actor0": a, "actor1": b,
                                               "collider0": str(self._decode(header.collider0)), "collider1": str(self._decode(header.collider1)),
                                               "type": str(header.type), "points": points,
                                               "positive_impulse": bool(np.isfinite(magnitude) and magnitude > 0.),
                                               "sum_point_impulse_magnitude_Ns": magnitude})
                if not np.isfinite(magnitude) and len(self.contact_errors) < 64:
                    self.contact_errors.append("nonfinite_contact_impulse")
        except Exception as exc:
            if len(self.contact_errors) < 64:
                self.contact_errors.append(repr(exc))

    def _allowed_pair(self, a, b, mode=None):
        mode = self.mode if mode is None else mode
        if a == b:
            return True
        if _under(a, self.robot_root) and _under(b, self.robot_root):
            return frozenset((a, b)) in self._adjacent
        for robot_path, other in ((a, b), (b, a)):
            if robot_path in self.fixed_paths.values() and _under(other, self.lift_root):
                return True
            if _under(other, self.paths["bob"]) and any(
                _under(robot_path, finger) for side in self.bob_hands for finger in self.fingers[side]
            ):
                return mode in {"short_preparation", "short_opening", "capture", "adjusting", "long_preparation", "long_opening"}
            if _under(other, self.paths["drum"]) and any(
                _under(robot_path, finger) for side in self.wheel_hands for finger in self.fingers[side]
            ):
                return mode == "adjusting"
        if not (_under(a, self.robot_root) or _under(b, self.robot_root)):
            # Pre-mounted Support against its bench is an intended fixture contact.
            return not any(_under(path, self.paths[name]) for path in (a, b) for name in ("bob", "drum"))
        return False

    def _consume_contacts(self):
        pending, self._pending_contacts = self._pending_contacts, []
        for report in pending:
            index = self._contact_count
            self._contact_count += 1
            self.contacts.append(report)
            if not report["positive_impulse"]:
                continue
            a, b, t = report["actor0"], report["actor1"], report["time_s"]
            for name in ("bob", "drum"):
                other = b if _under(a, self.paths[name]) else a if _under(b, self.paths[name]) else None
                if other is not None:
                    self._touch[name, "any"] = t
                    for side in self.arms:
                        for finger, path in enumerate(self.fingers[side]):
                            if _under(other, path):
                                self._touch[name, side, finger] = t
                    if name == "bob":
                        for trial in self.trials:
                            if (trial["free_start"] is not None and t >= trial["free_start"]["time_s"]-1e-12
                                    and (trial["closed_s"] is None or t <= trial["closed_s"]+1e-12)
                                    and len(trial["free_contact_indices"]) < 256):
                                trial["free_contact_indices"].append(index)
            if not self._allowed_pair(a, b, report.get("validator_mode", self.mode)):
                if len(self.unexpected_contacts) < 256:
                    self.unexpected_contacts.append(index)
                self._fail("unexpected_robot_or_mechanism_contact")
        self._cursor = self._contact_count

    def _bilateral(self, body, side, t, *, recent=False):
        memory = self.CONTACT_MEMORY_S if recent else self.dt*.51
        return all(self._touch.get((body, side, finger), -math.inf) >= t-memory for finger in (0, 1))

    def _bind_mechanism(self, expert):
        self._mech = expert.mechanism.system
        paths = list(self._mech.dof_paths[0])
        self._mech_indices = {key: paths.index(self.joints[key]) for key in ("wheel", "swing", "length")}
        if len(paths) != 3 or len(self._mech) != 1:
            raise ValueError("The single pendulum must remain one three-DOF articulation")
        self._mechanism_dof_paths = paths
        self._mechanism_links = list(self._mech.link_paths[0])
        self._bob_link_index = self._mechanism_links.index(self.paths["bob"])

    def _read_body_states(self):
        positions, orientations = self._body_view.get_world_poses()
        linear, angular = self._body_view.get_velocities()
        values = tuple(_array(value).reshape(-1, width) for value, width in
                       ((positions, 3), (orientations, 4), (linear, 3), (angular, 3)))
        if any(len(value) != len(self._body_paths) for value in values):
            raise ValueError("Batch rigid-body state count does not match actual paths")
        self._body_states = {path: tuple(value[index] for value in values)
                             for path, index in self._body_indices.items()}

    def _body_state(self, path):
        return self._body_states[path]

    def _mechanism_state(self, expert, t):
        if self._mech is None:
            self._bind_mechanism(expert)
        q = _array(self._mech.get_dof_positions()).ravel(); qv = _array(self._mech.get_dof_velocities()).ravel()
        effort = _array(self._mech.get_dof_efforts()).ravel()
        wi, si, li = [self._mech_indices[key] for key in ("wheel", "swing", "length")]
        states = {name: self._body_state(path) for name, path in self.paths.items()}
        sp, sq = states["support"][:2]; sr = _rotation(sq)
        pivot = sp+sr.apply(self.pivot_local)
        normal = (sr*self._swing_frame_rotation).apply(self._swing_axis); normal /= np.linalg.norm(normal)
        gplane = self.gravity-normal*(self.gravity@normal); g = float(np.linalg.norm(gplane)); down = gplane/g
        lateral = np.cross(normal, down); lateral /= np.linalg.norm(lateral)
        total_energy, bodies = 0., {}
        for name in ("bob", "drum", "rotor"):
            position, orientation, v, w = states[name]; parameters = self.mass_properties[name]
            rotation = _rotation(orientation); com = position+rotation.apply(parameters["com_local_m"])
            frame = rotation.as_matrix()@parameters["com_rotation"].as_matrix()
            inertia = frame@parameters["inertia_local"]@frame.T
            kinetic = .5*parameters["mass_kg"]*float(v@v)+.5*float(w@inertia@w)
            potential = -parameters["mass_kg"]*float(self.gravity@com)
            total_energy += kinetic+potential
            bodies[name] = {"position_m": position.tolist(), "quaternion_wxyz": orientation.tolist(),
                            "com_world_m": com.tolist(), "velocity_m_s": v.tolist(), "angular_velocity_rad_s": w.tolist(),
                            "kinetic_j": kinetic, "gravity_potential_j": potential,
                            "axis_inertia_kg_m2": float(normal@inertia@normal)}
        p = np.asarray(bodies["bob"]["com_world_m"]); relative = p-pivot; length = float(np.linalg.norm(relative))
        theta = math.degrees(math.atan2(float(relative@lateral), float(relative@down)))
        wheel_relative = (sr*self._wheel_frame0).inv()*(_rotation(states["drum"][1])*self._wheel_frame1)
        wrapped = float(wheel_relative.as_rotvec()@self._wheel_axis)
        if self._wrapped_beta is None:
            self._pose_beta = float(q[wi]); self._beta_pose_offset = float(q[wi])-wrapped
        else:
            self._pose_beta += _wrapped_increment(wrapped, self._wrapped_beta)
        self._wrapped_beta = wrapped
        potential_detent = self.detent["amplitude_Nm"]/self.detent["count"]*(1-math.cos(self.detent["count"]*q[wi]))
        total_energy += potential_detent
        tension, forces, torques, force_error = None, None, None, None
        try:
            force, torque = _incoming_wrench(self._mech.get_link_incoming_joint_force(), self._bob_link_index)
            child_rotation = _rotation(states["bob"][1])*self._length_frame1
            toward_pivot = child_rotation.inv().apply(-relative/length)
            tension = float(force@toward_pivot); forces, torques = force.tolist(), torque.tolist()
            if not np.isfinite(tension):
                tension = None; force_error = "nonfinite_incoming_force"
        except Exception as exc:
            force_error = repr(exc)
        expected_effort = None
        if self.rows:
            previous = self.rows[-1]["mechanism"]
            expected_effort = -self.detent["amplitude_Nm"]*math.sin(self.detent["count"]*previous["beta_joint_rad"])-self.detent["damping_Nm_s_rad"]*previous["beta_dot_rad_s"]
            if abs(effort[wi]-expected_effort) > 1e-6 or abs(effort[si]) > 1e-7 or abs(effort[li]) > 1e-7:
                self._fail("mechanism_effort_exceeds_declared_passive_detent_only")
        return {"bodies": bodies, "pivot_world_m": pivot.tolist(), "plane_normal": normal.tolist(),
                "lateral_axis": lateral.tolist(), "down_axis": down.tolist(), "effective_gravity_m_s2": g,
                "projection_m": float(relative@lateral), "plane_offset_m": float(relative@normal),
                "length_m": length, "angle_deg": theta, "beta_joint_rad": float(q[wi]),
                "beta_body_unwrapped_rad": self._pose_beta, "beta_body_wrapped_rad": wrapped,
                "beta_joint_pose_disagreement_rad": float(q[wi]-self._pose_beta), "beta_dot_rad_s": float(qv[wi]),
                "swing_joint_rad": float(q[si]), "swing_dot_rad_s": float(qv[si]),
                "length_joint_m": float(-q[li]), "length_dot_readback_m_s": float(-qv[li]),
                "mimic_error_m": float(-q[li]-self.lengths[0]-self.radius_reel*q[wi]),
                "joint_q": q.tolist(), "joint_velocity": qv.tolist(), "effort_readback": effort.tolist(),
                "expected_passive_effort_Nm": expected_effort, "detent_potential_j": potential_detent,
                "total_energy_j": total_energy, "line_tension_N": tension, "incoming_force_child_joint_N": forces,
                "incoming_torque_child_joint_Nm": torques, "incoming_force_error": force_error,
                "linear_speed_m_s": float(np.linalg.norm(states["bob"][2])),
                "angular_speed_rad_s": float(np.linalg.norm(states["bob"][3]))}

    def _robot_state(self, expert, step):
        system = expert.system
        q = _array(system.get_dof_positions()).ravel(); velocity = _array(system.get_dof_velocities()).ravel()
        effort = _array(system.get_dof_efforts()).ravel(); lower, upper = system.get_dof_limits()
        lower, upper = _array(lower).ravel(), _array(upper).ravel()
        if self._robot_indices is None:
            self._robot_dof_paths = list(system.dof_paths[0]); self._robot_indices = {}
            used = []
            for side in ("left", "right"):
                prefix = self.arms[side]["root"]+"/"
                arm = [next(i for i, path in enumerate(self._robot_dof_paths)
                            if path.startswith(prefix) and path.rsplit("/", 1)[-1] == "panda_joint"+str(j)) for j in range(1, 8)]
                fingers = [next(i for i, path in enumerate(self._robot_dof_paths)
                                if path.startswith(prefix) and path.rsplit("/", 1)[-1] == "panda_finger_joint"+str(j)) for j in (1, 2)]
                self._robot_indices[side] = {"arm": arm, "fingers": fingers}; used += arm+fingers
            if len(system) != 1 or len(q) != 18 or len(set(used)) != 18:
                raise ValueError("Expected one18DOF dual-Panda articulation with full-path mapping")
        acceleration = None if not self.rows else (velocity-np.asarray(self.rows[-1]["robot"]["velocity"]))/self.dt
        checks = {"positions_in_physical_limits": bool(np.all(q >= lower-1e-5) and np.all(q <= upper+1e-5)),
                  "finite_joint_state": bool(np.all(np.isfinite(np.r_[q, velocity, effort])))}
        for side, indices in self._robot_indices.items():
            arm, fingers = indices["arm"], indices["fingers"]
            checks[side+"_arm_velocity"] = bool(np.all(np.abs(velocity[arm]) <= self.VELOCITY_LIMITS+1e-5))
            checks[side+"_arm_acceleration"] = bool(acceleration is None or np.all(np.abs(acceleration[arm]) <= self.ACCELERATION_LIMITS+1e-5))
            checks[side+"_finger_velocity_0p05m_s"] = bool(np.all(np.abs(velocity[fingers]) <= .05+1e-5))
        return {"positions": q.tolist(), "velocity": velocity.tolist(),
                "acceleration": None if acceleration is None else acceleration.tolist(),
                "effort_readback": effort.tolist(), "limits_lower": lower.tolist(), "limits_upper": upper.tolist(), "checks": checks}

    def _clearances(self, mechanism, hand_states):
        length = mechanism["length_m"]; radius = self.bob_radius
        angle = math.radians(self.ANGLE_DEG+self.ANGLE_TOL_DEG)
        sweep = np.array([[-length*math.sin(angle)-radius, -radius, length*math.cos(angle)-radius],
                          [length*math.sin(angle)+radius, radius, length+radius]])
        axes = np.asarray([mechanism["lateral_axis"], mechanism["plane_normal"], mechanism["down_axis"]])
        pivot = np.asarray(mechanism["pivot_world_m"]); values = {}
        for path, state in hand_states.items():
            points = _rotation(state[1]).apply(self._hand_corners[path])+state[0]
            local = (points-pivot)@axes.T
            values[path] = _distance(np.array([local.min(axis=0), local.max(axis=0)]), sweep)
        return values

    def _check_invariants(self):
        current = self._context.get_stage()
        if not current or current.GetRootLayer().identifier != self._stage_identifier:
            self._fail("stage_replaced_or_reset")
        if self._invariant_snapshot() != self._protected:
            self._fail("mass_joint_frames_limits_or_mimic_constants_changed")
        mass = float(_array(self.views[self.paths["bob"]].get_masses()).ravel()[0])
        if abs(mass-self.mass) >= self.MASS_TOL_KG:
            self._fail("same_bob_mass_not_preserved")
        for key in ("wheel", "swing", "length"):
            schemas = self.stage.GetPrimAtPath(self.joints[key]).GetAppliedSchemas()
            if any(str(name).startswith("PhysicsDriveAPI:") for name in schemas):
                self._fail("extra_mechanism_joint_drive_present")

    def _calibrate_tension(self, row):
        if self.tension_calibration["verified"]:
            return
        state = row["mechanism"]
        if (abs(state["angle_deg"]) < 1. and state["linear_speed_m_s"] < self.REST_SPEED_M_S
                and row["time_s"]-self._touch.get(("bob", "any"), -math.inf) > self.CONTACT_MEMORY_S):
            expected = self.mass*state["effective_gravity_m_s2"]
            measured = state["line_tension_N"]
            if len(self.tension_calibration["samples"]) < 64:
                self.tension_calibration["samples"].append({"step": row["step"], "measured_N": measured,
                                                            "expected_static_mg_N": expected, "error": state["incoming_force_error"]})
            if measured is not None and measured > 0 and abs(measured-expected) <= .10*expected:
                self.tension_calibration.update(verified=True, sign="positive parent-to-child force toward pivot",
                                                coordinate="child-side Length joint frame; transformed once to radial direction")

    def _track_grasp(self, index, row):
        trial = self.trials[index]; state = row["mechanism"]
        if trial["opening"] is not None or not row["bob_bilateral_current"]:
            return
        captured = {"time_s": row["time_s"], "step": row["step"], "mechanism": copy.deepcopy(state)}
        if trial["first_grasp"] is None:
            trial["first_grasp"] = captured
        if row["step"] > 0:
            trial["bilateral_contact_s"] += self.dt
        angle = abs(state["angle_deg"])
        trial["held_angle_min_deg"] = angle if trial["held_angle_min_deg"] is None else min(trial["held_angle_min_deg"], angle)
        trial["held_angle_max_deg"] = angle if trial["held_angle_max_deg"] is None else max(trial["held_angle_max_deg"], angle)
        if (abs(angle-self.ANGLE_DEG) <= self.ANGLE_TOL_DEG and state["linear_speed_m_s"] < self.REST_SPEED_M_S
                and state["angular_speed_rad_s"] < self.REST_OMEGA_RAD_S):
            trial["hold"] = captured

    def _track_measurement(self, index, row):
        trial = self.trials[index]; state = row["mechanism"]; t = row["time_s"]
        if trial["closed_s"] is not None or trial["opening"] is None:
            return
        if (trial["free_start"] is None and t > trial["opening"]["time_s"]
                and t-self._touch.get(("bob", "any"), -math.inf) >= self.CONTACT_MEMORY_S
                and min(row["hand_sweep_clearance_m"].values()) >= self.WITHDRAW_M):
            trial["free_start"] = copy.deepcopy(row)
            trial["_previous"] = {"time_s": t, "projection_m": state["projection_m"], "total_energy_j": state["total_energy_j"]}
            self.mode = "short_free" if index == 0 else "long_free"
        if trial["free_start"] is None:
            return
        initial = trial["free_start"]["mechanism"]
        trial["max_length_drift_m"] = max(trial["max_length_drift_m"], abs(state["length_m"]-initial["length_m"]))
        trial["max_nominal_length_error_m"] = max(trial["max_nominal_length_error_m"], abs(state["length_m"]-self.lengths[index]))
        trial["max_plane_drift_m"] = max(trial["max_plane_drift_m"], abs(state["plane_offset_m"]-initial["plane_offset_m"]))
        trial["length_sum_m"] += state["length_m"]; trial["free_samples"] += 1
        quantities = [("raw_energy", state["total_energy_j"], "j")]
        amplitude = row["swing_energy_amplitude_deg"]
        if amplitude is None:
            trial["unresolved_amplitude_samples"] += 1
        else:
            quantities.append(("equivalent_amplitude", amplitude, "deg"))
        for key, value, suffix in quantities:
            for end, function in (("min", min), ("max", max)):
                name = key+"_"+end+"_"+suffix
                trial[name] = value if trial[name] is None else function(trial[name], value)
        current = {"time_s": t, "projection_m": state["projection_m"], "total_energy_j": state["total_energy_j"]}
        crossing = _crossing(trial["_previous"], current, trial["_side"])
        if crossing is not None and len(trial["crossings"]) < 11:
            trial["crossings"].append(crossing)
            if len(trial["crossings"]) == 11:
                trial["completed_s"] = crossing["time_s"]
        trial["_previous"] = current

    def _track_capture_and_adjustment(self, row):
        state = row["mechanism"]
        if self.capture is not None and self.capture["first_bilateral_contact"] is None and row["bob_bilateral_current"]:
            self.capture["first_bilateral_contact"] = {"time_s": row["time_s"], "mechanism": copy.deepcopy(state)}
        if self.capture is not None and self.mode == "capture" and row["bob_bilateral_current"]:
            self.capture["bilateral_contact_s"] += self.dt
        if self.mode != "adjusting":
            return
        adjustment = self.adjustment
        previous = self.rows[-1]["mechanism"] if self.rows else state
        delta = state["beta_joint_rad"] - previous["beta_joint_rad"]
        reel_contact = any(
            self._touch.get(("drum", side, finger), -math.inf) >= row["time_s"] - self.CONTACT_MEMORY_S
            for side in self.wheel_hands for finger in (0, 1)
        )
        if "reel_motion_started_s" in adjustment and adjustment["reel_motion_started_s"] is None:
            # Count net movement under real finger contact so passive drift and jitter
            # during preparation cannot start the continuous-support measurement.
            if not reel_contact:
                return
            contact_delta = adjustment.get("_prestart_reel_delta_rad", 0.) + delta
            adjustment["_prestart_reel_delta_rad"] = contact_delta
            if contact_delta * self.radius_reel <= self.INVARIANT_LENGTH_TOL_M:
                return
            adjustment["reel_motion_started_s"] = row["time_s"]
        adjustment["sample_count"] += 1
        if row["bob_bilateral_recent"]:
            adjustment["held_samples"] += 1; adjustment["_gap_s"] = 0.
        else:
            adjustment["_gap_s"] += self.dt
            adjustment["max_hold_gap_s"] = max(adjustment["max_hold_gap_s"], adjustment["_gap_s"])
        if row["wheel_bilateral_current"]:
            adjustment["wheel_bilateral_s"] += self.dt
        if delta > 0 and reel_contact:
            adjustment["_wheel_payout_during_contact_rad"] = adjustment.get("_wheel_payout_during_contact_rad", 0.) + delta
        if row["wheel_bilateral_recent"]:
            adjustment["wheel_rotation_during_bilateral_rad"] += abs(delta)
        adjustment["wheel_total_angular_travel_rad"] += abs(delta)
        adjustment["max_abs_ball_angle_deg"] = max(adjustment["max_abs_ball_angle_deg"], abs(state["angle_deg"]))
        tension = state["line_tension_N"]
        if tension is None:
            adjustment["missing_tension_samples"] += 1
        else:
            adjustment["min_tension_N"] = tension if adjustment["min_tension_N"] is None else min(adjustment["min_tension_N"], tension)

    def sample(self, expert):
        self._expert = expert; step = int(expert.steps); t = step*self.dt
        if step == self._last_step:
            return self.rows[-1]
        if self._last_step >= 0 and step != self._last_step+1:
            self._fail("not_continuous240Hz_physical_state_sampling")
        if self._last_step < 0 and step != 0:
            self._fail("missing_step_zero_sample")
        self._consume_contacts(); self._check_invariants()
        self._read_body_states()
        mechanism = self._mechanism_state(expert, t)
        hand_states = {path: self._body_state(path) for path in self.hands}
        robot = self._robot_state(expert, step)
        fixed_drift = {}
        for name, path in self.fixed_paths.items():
            p, q = self._body_state(path)[:2]; initial_p, initial_q = self._fixed_initial[name]
            fixed_drift[name] = {"translation_m": float(np.linalg.norm(p-initial_p)),
                                 "rotation_rad": float((_rotation(q)*_rotation(initial_q).inv()).magnitude())}
        table_height = float(self.metadata["laboratory"]["table_surface_z_m"])
        for name, path in self.fixed_paths.items():
            height = float(self._body_state(path)[0][2])
            fixed_drift[name]["height_world_m"] = height
            if height > table_height+1e-6:
                self._fail("robot_mount_above_tabletop:"+name)
        for side, path in self.mounts.items():
            p, q = self._frame(path); ip, iq = self._mount_initial[side]
            if float(p[2]) > table_height+1e-6:
                self._fail("robot_mount_above_tabletop:lift_"+side)
            fixed_drift["lift_"+side] = {"translation_m": float(np.linalg.norm(p-ip)),
                                         "rotation_rad": float((_rotation(q)*_rotation(iq).inv()).magnitude())}
        sp, sq = self._body_state(self.paths["support"])[:2]
        fixed_drift["support"] = {"translation_m": float(np.linalg.norm(sp-self._support_initial[0])),
                                  "rotation_rad": float((_rotation(sq)*_rotation(self._support_initial[1]).inv()).magnitude())}
        for key, value in fixed_drift.items():
            if value["translation_m"] >= self.INVARIANT_LENGTH_TOL_M or value["rotation_rad"] >= self.FIXED_ROTATION_RAD:
                self._fail("fixed_mount_or_base_drift:"+key)
        for key, passed in robot["checks"].items():
            if not passed:
                self._fail("robot_hardware:"+key)
        if abs(mechanism["mimic_error_m"]) >= self.INVARIANT_LENGTH_TOL_M:
            self._fail("native_wheel_length_coupling_error")
        if abs(mechanism["beta_joint_pose_disagreement_rad"])*self.radius_reel >= self.INVARIANT_LENGTH_TOL_M:
            self._fail("actual_wheel_pose_disagrees_with_joint_rotation")
        bob = mechanism["bodies"]["bob"]
        radial_potential = self.mass*mechanism["effective_gravity_m_s2"]*mechanism["length_m"]*(1-math.cos(math.radians(mechanism["angle_deg"])))
        swing_energy = bob["kinetic_j"]+radial_potential
        amplitude = math.degrees(math.acos(float(np.clip(1-swing_energy/(self.mass*mechanism["effective_gravity_m_s2"]*mechanism["length_m"]), -1., 1.))))
        row = {"step": step, "time_s": t, "phase": str(expert.phase), "validator_mode": self.mode,
               "mechanism": mechanism, "robot": robot, "fixed_drift": fixed_drift,
               "hands": {path: {"position_m": state[0].tolist(), "quaternion_wxyz": state[1].tolist(),
                                  "velocity_m_s": state[2].tolist(), "angular_velocity_rad_s": state[3].tolist()}
                         for path, state in hand_states.items()},
               "hand_sweep_clearance_m": self._clearances(mechanism, hand_states),
               "swing_energy_amplitude_deg": amplitude,
               "bob_bilateral_current": self._bilateral("bob", self.bob_arm, t),
               "bob_bilateral_recent": self._bilateral("bob", self.bob_arm, t, recent=True),
               "wheel_bilateral_current": self._bilateral("drum", self.wheel_arm, t),
               "wheel_bilateral_recent": self._bilateral("drum", self.wheel_arm, t, recent=True)}
        if self.initial is None:
            self.initial = copy.deepcopy(row)
        self._calibrate_tension(row)
        if self.mode == "short_preparation":
            self._track_grasp(0, row)
        if self.mode == "long_preparation":
            self._track_grasp(1, row)
        for i in range(2):
            self._track_measurement(i, row)
        self._track_capture_and_adjustment(row)
        self._record_arm_extrema(row)
        self.rows.append(row); self._last_step = step
        return row

    def begin_release(self, group, expert):
        group = int(group); expected = "short_preparation" if group == 0 else "long_preparation"
        if group not in (0, 1) or self.mode != expected or self.trials[group]["opening"] is not None:
            raise RuntimeError("Release event violates the continuous two-length experiment order")
        row = self.sample(expert); trial = self.trials[group]; state = row["mechanism"]
        trial["opening"] = copy.deepcopy(row)
        trial["_side"] = 1. if state["angle_deg"] >= 0 else -1.
        pivot = np.asarray(state["pivot_world_m"]); down = np.asarray(state["down_axis"])
        datum = -self.mass*float(self.gravity@(pivot+down*self.lengths[group]))
        for name in ("drum", "rotor"):
            datum += -self.mass_properties[name]["mass_kg"]*float(self.gravity@np.asarray(state["bodies"][name]["com_world_m"]))
        trial["energy_datum_j"] = datum
        self.mode = "short_opening" if group == 0 else "long_opening"
        self.events.append({"event": "begin_release", "group": group, "time_s": row["time_s"]})
        return copy.deepcopy(trial["opening"])

    def ready(self, group):
        return len(self.trials[int(group)]["crossings"]) == 11

    def close_measurement(self, group, expert, *, retry_invalid=False, ignored_checks=()):
        group = int(group); row = self.sample(expert); trial = self.trials[group]
        if not self.ready(group) or trial["closed_s"] is not None:
            raise RuntimeError("Close a measurement once, after11actual same-direction crossings")
        trial["closed_s"] = row["time_s"]
        verdict = self._trial_result(group)
        if not all(passed for name, passed in verdict["checks"].items() if name not in ignored_checks):
            self._fail("closed_measurement_failed:"+str(group))
            if retry_invalid:
                return verdict
        if group == 0:
            self.mode = "capture"
            self.capture = {"free_window_closed_s": row["time_s"], "before": copy.deepcopy(row["mechanism"]),
                            "first_bilateral_contact": None, "bilateral_contact_s": 0., "braked": None}
        else:
            self.mode = "done"
        self.events.append({"event": "close_measurement", "group": group, "time_s": row["time_s"]})
        return verdict

    def begin_adjustment(self, expert):
        row = self.sample(expert); state = row["mechanism"]
        if self.mode != "capture" or self.capture is None or self.adjustment is not None:
            raise RuntimeError("Adjustment must follow the closed short measurement and physical capture")
        checks = {"captured_with_two_real_fingers": self.capture["first_bilateral_contact"] is not None,
                  "capture_contact_at_least_50ms": self.capture["bilateral_contact_s"]+1e-12 >= self.MIN_BILATERAL_S,
                  "ball_still_held": row["bob_bilateral_recent"],
                  "ball_near_vertical": abs(state["angle_deg"]) <= 1.,
                  "ball_translation_stopped": state["linear_speed_m_s"] < self.REST_SPEED_M_S,
                  "ball_rotation_stopped": state["angular_speed_rad_s"] < self.REST_OMEGA_RAD_S,
                  "actual_short_length": abs(state["length_m"]-self.lengths[0]) < self.LENGTH_TOL_M}
        if not all(checks.values()):
            raise RuntimeError("Actual capture/braking not ready: "+", ".join(k for k, v in checks.items() if not v))
        self.capture["braked"] = copy.deepcopy(state)
        self.adjustment = {"start_s": row["time_s"], "start": copy.deepcopy(state), "start_checks": checks,
                           "end_s": None, "end": None, "end_checks": None,
                           "sample_count": 0, "held_samples": 0, "max_hold_gap_s": 0., "_gap_s": 0.,
                           "wheel_bilateral_s": 0., "wheel_rotation_during_bilateral_rad": 0.,
                           "wheel_total_angular_travel_rad": 0., "max_abs_ball_angle_deg": abs(state["angle_deg"]),
                           "min_tension_N": None, "missing_tension_samples": 0}
        self.mode = "adjusting"
        self.events.append({"event": "begin_adjustment", "time_s": row["time_s"]})
        return copy.deepcopy(self.adjustment)

    def length_tolerance_m(self, target_m):
        if self.relative_error_tolerance is None:
            return self.LENGTH_TOL_M
        return target_m * self.relative_error_tolerance

    def allows_length_error(self, error_m, target_m):
        return self._within_error(error_m, self.length_tolerance_m(target_m))

    def _within_error(self, error, limit):
        if self.relative_error_tolerance is None:
            return error < limit
        return error <= limit + 1e-12

    def _adjustment_end_checks(self, row):
        adjustment = self.adjustment; state = row["mechanism"]; start = adjustment["start"]
        delta_beta = state["beta_joint_rad"]-start["beta_joint_rad"]
        delta_pose = state["beta_body_unwrapped_rad"]-start["beta_body_unwrapped_rad"]
        delta_length = state["length_m"]-start["length_m"]
        expected_length = self.lengths[1]-self.lengths[0]
        expected_beta = 2*math.pi*expected_length/self.line_per_turn
        beta_tolerance = self.length_tolerance_m(expected_length)/self.radius_reel
        readback_tolerance = self.INVARIANT_LENGTH_TOL_M/self.radius_reel
        window_start = row["time_s"] - self.STABILITY_WINDOW_S - 1e-12
        window = []
        for sample in reversed(self.rows):
            if sample["time_s"] < window_start:
                break
            window.append(sample)
        if not window or window[0]["step"] != row["step"]:
            window.append(row)
        complete_window = len(window) >= round(self.STABILITY_WINDOW_S/self.dt)+1
        lengths = [value["mechanism"]["length_m"] for value in window]
        angles = [value["mechanism"]["beta_joint_rad"] for value in window]
        no_wheel_contacts = row["time_s"]-self._touch.get(("drum", "any"), -math.inf) >= self.STABILITY_WINDOW_S
        held = adjustment["held_samples"]/max(1, adjustment["sample_count"])
        checks = {"actual_two_net_wheel_turns": abs(delta_beta-expected_beta) < beta_tolerance,
                  "body_pose_confirms_two_turns": abs(delta_pose-expected_beta) < beta_tolerance,
                  "joint_and_body_rotation_agree": abs(delta_pose-delta_beta) < readback_tolerance,
                  "actual_length_increased_0p2m": self.allows_length_error(abs(delta_length-expected_length), expected_length),
                  "actual_long_length": self.allows_length_error(abs(state["length_m"]-self.lengths[1]), self.lengths[1]),
                  "wheel_grasped_with_two_fingers": adjustment["wheel_bilateral_s"]+1e-12 >= self.MIN_BILATERAL_S,
                  "wheel_actually_rotated_under_bilateral_contact": adjustment["wheel_rotation_during_bilateral_rad"] > readback_tolerance,
                  "ball_continuously_held": held >= self.HOLD_MIN_COVERAGE and adjustment["max_hold_gap_s"] <= self.HOLD_MAX_GAP_S,
                  "ball_still_held": row["bob_bilateral_recent"],
                  "ball_kept_near_vertical": adjustment["max_abs_ball_angle_deg"] <= 1.,
                  "actual_tension_API_calibrated": self.tension_calibration["verified"],
                  "no_missing_tension_data": adjustment["missing_tension_samples"] == 0,
                  "line_not_used_as_compressive_rod": adjustment["min_tension_N"] is not None and adjustment["min_tension_N"] >= -self.TENSION_NUMERIC_N,
                  "wheel_hand_released_for_stability_window": no_wheel_contacts,
                  "actual_length_stable_after_wheel_release": complete_window and self.allows_length_error(float(np.ptp(lengths)), self.lengths[1]),
                  "actual_wheel_position_stable": complete_window and self.allows_length_error(float(np.ptp(angles))*self.radius_reel, expected_length)}
        values = {"delta_beta_joint_rad": delta_beta, "delta_beta_body_rad": delta_pose,
                  "actual_net_turns": delta_beta/(2*math.pi), "delta_actual_length_m": delta_length,
                  "actual_length_m": state["length_m"],
                  "wheel_paid_out_with_finger_contact": (
                      delta_beta > readback_tolerance
                      and adjustment.get("_wheel_payout_during_contact_rad", 0.) > readback_tolerance
                  ),
                  "beta_tolerance_rad_from_length": beta_tolerance, "beta_readback_tolerance_rad": readback_tolerance,
                  "hold_coverage_fraction": held,
                  "reel_motion_started_s": adjustment.get("reel_motion_started_s"),
                  "stability_length_span_m": float(np.ptp(lengths)) if lengths else None,
                  "stability_wheel_angular_span_rad": float(np.ptp(angles)) if angles else None,
                  "wheel_velocity_readback_rad_s": state["beta_dot_rad_s"],
                  "length_velocity_readback_m_s": state["length_dot_readback_m_s"]}
        return checks, values

    def end_adjustment(self, expert, *, required_checks=None):
        row = self.sample(expert)
        if self.mode != "adjusting" or self.adjustment is None:
            raise RuntimeError("No physical length adjustment is in progress")
        checks, values = self._adjustment_end_checks(row)
        if required_checks is not None:
            checks = {name: checks[name] for name in required_checks}
        if not all(checks.values()):
            raise RuntimeError("Physical adjustment not ready: "+", ".join(k for k, v in checks.items() if not v))
        self.adjustment.update(end_s=row["time_s"], end=copy.deepcopy(row["mechanism"]), end_checks=checks, measurements=values)
        self.mode = "long_preparation"
        self._track_grasp(1, row)
        self.events.append({"event": "end_adjustment", "time_s": row["time_s"]})
        return {"checks": checks, **values}

    def _trial_result(self, index):
        trial = self.trials[index]
        opening = trial["opening"]; state = None if opening is None else opening["mechanism"]
        free = trial["free_start"]; fs = None if free is None else free["mechanism"]
        crossings = trial["crossings"]; times = np.array([value["time_s"] for value in crossings])
        periods = np.diff(times); complete = len(times) == 11 and bool(np.all(periods > 0))
        period = float(periods.mean()) if complete else None
        cv = float(periods.std()/periods.mean()) if complete else None
        mean_length = trial["length_sum_m"]/trial["free_samples"] if trial["free_samples"] else None
        theory, period_error = None, None
        if mean_length is not None and fs is not None:
            axis_inertia = sum(fs["bodies"][name]["axis_inertia_kg_m2"] for name in ("bob", "rotor"))
            # The passive reel permits only micrometre radial compliance. The
            # comparison model retains actual Bob+carrier inertia and measured amplitude.
            amplitude = math.radians(free["swing_energy_amplitude_deg"])
            theory = float(4*math.sqrt((self.mass*mean_length**2+axis_inertia)/(self.mass*fs["effective_gravity_m_s2"]*mean_length))*ellipk(math.sin(amplitude/2)**2))
            if period is not None:
                period_error = abs(period-theory)/theory
        energies = [value["total_energy_j"] for value in crossings]
        statistics = {"growth_fraction": None, "span_fraction": None, "phase_energy_j": []}
        if opening is not None:
            statistics = _energy_statistics(energies, state["total_energy_j"], trial["energy_datum_j"])
        first, hold = trial["first_grasp"], trial["hold"]
        checks = {"opening_registered": opening is not None,
                  "same_bob_grasped_with_both_fingers": trial["bilateral_contact_s"]+1e-12 >= self.MIN_BILATERAL_S,
                  "held_motion_started_near_zero": bool(first is not None and abs(first["mechanism"]["angle_deg"]) <= 1.),
                  "actual_held_motion_reached_30deg": trial["held_angle_max_deg"] is not None and trial["held_angle_max_deg"] >= self.ANGLE_DEG-self.ANGLE_TOL_DEG,
                  "measured_stationary_hold_precedes_opening": bool(hold is not None and opening is not None and opening["time_s"]-hold["time_s"] <= self.dt+1e-12),
                  "opening_angle_within_tolerance": bool(state is not None and abs(abs(state["angle_deg"])-self.ANGLE_DEG) <= self.ANGLE_TOL_DEG),
                  "opening_actual_length_matches_group": bool(state is not None and abs(state["length_m"]-self.lengths[index]) < self.LENGTH_TOL_M),
                  "opening_translation_nearly_stationary": bool(state is not None and state["linear_speed_m_s"] < self.REST_SPEED_M_S),
                  "opening_rotation_nearly_stationary": bool(state is not None and state["angular_speed_rad_s"] < self.REST_OMEGA_RAD_S),
                  "opening_energy_amplitude_matches_30deg": bool(opening is not None and abs(opening["swing_energy_amplitude_deg"]-self.ANGLE_DEG) <= self.ANGLE_TOL_DEG),
                  "hands_clear_full_sweep_before_timing": bool(free is not None and min(free["hand_sweep_clearance_m"].values()) >= self.WITHDRAW_M),
                  "eleven_same_direction_crossings_for_ten_periods": bool(complete),
                  "independently_closed_measurement_window": trial["closed_s"] is not None,
                  "no_bob_contact_during_this_free_window": not trial["free_contact_indices"],
                  "actual_free_length_within_tolerance": free is not None and trial["max_nominal_length_error_m"] < self.LENGTH_TOL_M,
                  "length_drift_within_tolerance": free is not None and trial["max_length_drift_m"] < self.LENGTH_TOL_M,
                  "plane_drift_within_tolerance": free is not None and trial["max_plane_drift_m"] < self.LENGTH_TOL_M,
                  "period_error_within_tolerance": period_error is not None and period_error < self.PERIOD_ERROR,
                  "period_cv_within_tolerance": cv is not None and cv < self.PERIOD_CV,
                  "same_phase_energy_growth_within_tolerance": statistics["growth_fraction"] is not None and statistics["growth_fraction"] <= self.ENERGY_GROWTH,
                  "same_phase_energy_span_within_tolerance": statistics["span_fraction"] is not None and statistics["span_fraction"] < self.ENERGY_SPAN,
                  "free_energy_amplitude_within_tolerance": bool(free is not None and trial["equivalent_amplitude_min_deg"] >= self.ANGLE_DEG-self.ANGLE_TOL_DEG
                                                                                 and trial["equivalent_amplitude_max_deg"] <= self.ANGLE_DEG+self.ANGLE_TOL_DEG)}
        result = {key: copy.deepcopy(value) for key, value in trial.items() if not key.startswith("_")}
        result.update(nominal_length_m=self.lengths[index], actual_mean_length_m=mean_length,
                      individual_periods_s=periods.tolist(), period_mean_s=period, period_cv=cv,
                      model_period_s=theory, period_relative_error=period_error,
                      same_phase_energy=statistics, checks=checks, success=bool(all(checks.values())))
        return result

    def finish(self, expert):
        self.sample(expert); self._consume_contacts()
        trials = [self._trial_result(i) for i in range(2)]
        opening = [value["opening"] for value in self.trials]
        matched_angle = bool(all(value is not None for value in opening) and
                             abs(abs(opening[0]["mechanism"]["angle_deg"])-abs(opening[1]["mechanism"]["angle_deg"])) < self.ANGLE_TOL_DEG)
        checks = {"robot_mount_not_above_tabletop": not any("robot_mount_above_tabletop" in f for f in self.failures),
                  "one_continuous_stage_and_bob": not any("resync" in f or "stage" in f or "mass" in f or "frame" in f for f in self.failures),
                  "all_240Hz_samples_and_invariants_and_hardware": not self.failures,
                  "all_two_group_measurements": all(value["success"] for value in trials),
                  "matched_actual_release_angles": matched_angle,
                  "longer_length_measured_longer_period": bool(all(value["period_mean_s"] is not None for value in trials) and trials[1]["period_mean_s"] > trials[0]["period_mean_s"]),
                  "physical_capture_and_braking_between_groups": bool(self.capture is not None and self.capture["first_bilateral_contact"] is not None and self.capture["braked"] is not None),
                  "true_two_turn_length_adjustment_completed": bool(self.adjustment is not None and self.adjustment["end_s"] is not None and all(self.adjustment["end_checks"].values())),
                  "actual_line_tension_readback_calibrated": self.tension_calibration["verified"],
                  "no_unexpected_collision": not self.unexpected_contacts,
                  "contact_subscription_without_errors": not self.contact_errors,
                  "finished_after_second_measurement": self.mode == "done"}
        failed = [name for name, value in checks.items() if not value]
        for i, result in enumerate(trials):
            failed += ["group"+str(i)+":"+name for name, value in result["checks"].items() if not value]
        failed += self.failures
        success = bool(all(checks.values()))
        maximum_velocity, maximum_acceleration = {}, {}
        if self._robot_indices is not None:
            for side in self._robot_indices:
                maximum_velocity[side] = self._max_velocity[side].tolist() if side in self._max_velocity else [0.]*7
                maximum_acceleration[side] = self._max_acceleration[side].tolist() if side in self._max_acceleration else [0.]*7
        return {"success": success, "pass": success, "completion_time_s": expert.steps*self.dt if success else None,
                "physical_end_time_s": expert.steps*self.dt, "physics_dt_s": self.dt,
                "bob_path": self.paths["bob"], "bob_actual_mass_kg": self.mass, "gravity_world_m_s2": self.gravity.tolist(),
                "mass_properties_readback": {name: {"mass_kg": value["mass_kg"], "com_local_m": value["com_local_m"].tolist(),
                                                      "com_quaternion_wxyz": np.roll(value["com_rotation"].as_quat(), 1).tolist(),
                                                      "inertia_local_kg_m2": value["inertia_local"].tolist()} for name, value in self.mass_properties.items()},
                "checks": checks,
                "failed": list(dict.fromkeys(failed)), "trials": trials, "capture": self.capture,
                "adjustment": None if self.adjustment is None else {k: copy.deepcopy(v) for k, v in self.adjustment.items() if not k.startswith("_")},
                "events": self.events, "initial": self.initial, "samples": list(self.rows), "contacts": list(self.contacts),
                "unexpected_contact_indices": self.unexpected_contacts, "contact_callback_errors": self.contact_errors,
                "tension_calibration": self.tension_calibration, "robot_dof_paths": getattr(self, "_robot_dof_paths", None),
                "mechanism_dof_paths": getattr(self, "_mechanism_dof_paths", None),
                "actual_arm_max_velocity_rad_s": maximum_velocity, "actual_arm_max_acceleration_rad_s2": maximum_acceleration,
                "limits": {"length_m": self.LENGTH_TOL_M, "invariant_length_m": self.INVARIANT_LENGTH_TOL_M,
                           "release_angle_deg": self.ANGLE_DEG,
                           "release_angle_tolerance_deg": self.ANGLE_TOL_DEG, "period_error": self.PERIOD_ERROR,
                           "period_cv": self.PERIOD_CV, "same_phase_energy_growth": self.ENERGY_GROWTH,
                           "same_phase_energy_span": self.ENERGY_SPAN, "finger_speed_m_s": .05,
                           "arm_speed_rad_s": self.VELOCITY_LIMITS.tolist(), "arm_acceleration_rad_s2": self.ACCELERATION_LIMITS.tolist(),
                           "stable_after_wheel_release_s": self.STABILITY_WINDOW_S, "tension_numeric_tolerance_N": self.TENSION_NUMERIC_N},
                "model": "same passive angular-linear mimic and sine detent; finite actual Bob and pivot-carrier inertia; no air drag",
                "energy_method": "Total movable-body kinetic+gravity+detent energy at same-direction center crossings; fixed gravitational datum removed per group; raw instantaneous waveform retained",
                "effort_scope": "Readback is retained without claiming it equals all implicit-PD plus feed-forward motor output; total torque bounds require source/control review",
                "sources": ["https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html",
                            "https://docs.omniverse.nvidia.com/kit/docs/omni_physics/109.0/extensions/runtime/source/omni.physics.tensors/docs/api/python.html",
                            "https://frankarobotics.github.io/docs/robot_specifications.html",
                            "https://download.franka.de/documents/100010_Product%20Manual%20Franka%20Emika%20Robot_10.21_EN.pdf"]}

    def close(self):
        self._subscription = None
        if self._notice is not None:
            self._notice.Revoke(); self._notice = None
