"""Independent physical-state scoring for the configured ramp releases."""
from collections import deque
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, UsdPhysics, Gf

def array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=float)

def rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q), -1)).as_matrix()

def under(path, root):
    return path == root or path.startswith(root + "/")

def box_distance(a, b):
    return float(np.linalg.norm(np.maximum(np.maximum(a[0]-b[1], b[0]-a[1]), 0.)))

def point_triangles(points, triangles):
    """Exact squared point-to-triangle distances, with no spatial-index dependency."""
    p = points[:, None, :]
    a, b, c = (triangles[None, :, i, :] for i in range(3))
    ab, ac = b-a, c-a
    n = np.cross(ab, ac); nn = np.sum(n*n, axis=-1)
    ap = p-a
    signed = np.sum(ap*n, axis=-1)
    projection = p-signed[..., None]*n/np.maximum(nn[..., None], 1e-30)
    bary0 = np.sum(ab*ab, axis=-1); bary1 = np.sum(ab*ac, axis=-1); bary2 = np.sum(ac*ac, axis=-1)
    v0 = projection-a
    v1 = np.sum(v0*ab, axis=-1); v2 = np.sum(v0*ac, axis=-1)
    den = bary0*bary2-bary1*bary1
    u = (bary2*v1-bary1*v2)/np.maximum(den, 1e-30)
    v = (bary0*v2-bary1*v1)/np.maximum(den, 1e-30)
    inside = (u >= -1e-12) & (v >= -1e-12) & (u+v <= 1+1e-12) & (nn > 1e-24)
    best = np.where(inside, signed*signed/np.maximum(nn, 1e-30), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        direction = end-start
        t = np.clip(np.sum((p-start)*direction, axis=-1) /
                    np.maximum(np.sum(direction*direction, axis=-1), 1e-30), 0., 1.)
        d = p-start-t[..., None]*direction
        best = np.minimum(best, np.sum(d*d, axis=-1))
    return best

def edges_triangles_intersect(edges, triangles):
    if not len(edges) or not len(triangles):
        return False
    origin = edges[:, None, 0, :]
    direction = edges[:, None, 1, :]-origin
    a, b, c = (triangles[None, :, i, :] for i in range(3))
    e1, e2 = b-a, c-a
    h = np.cross(direction, e2); det = np.sum(e1*h, axis=-1)
    inverse = np.where(np.abs(det) > 1e-15, 1./np.where(det == 0, 1., det), 0.)
    s = origin-a; u = inverse*np.sum(s*h, axis=-1)
    q = np.cross(s, e1); v = inverse*np.sum(direction*q, axis=-1)
    t = inverse*np.sum(e2*q, axis=-1)
    return bool(np.any((np.abs(det) > 1e-15) & (u >= -1e-10) & (v >= -1e-10) &
                       (u+v <= 1+1e-10) & (t >= -1e-10) & (t <= 1+1e-10)))

def edge_distances(a, b):
    """Squared segment-to-segment distances, including parallel segments."""
    p, q = a[:, None, 0, :], b[None, :, 0, :]
    u, v = a[:, None, 1, :]-p, b[None, :, 1, :]-q
    w = p-q
    aa, bb, cc = np.sum(u*u, -1), np.sum(u*v, -1), np.sum(v*v, -1)
    dd, ee = np.sum(u*w, -1), np.sum(v*w, -1)
    den = aa*cc-bb*bb
    ss = (bb*ee-cc*dd)/np.maximum(den, 1e-30)
    tt = (aa*ee-bb*dd)/np.maximum(den, 1e-30)
    interior = (den > 1e-24) & (ss >= 0) & (ss <= 1) & (tt >= 0) & (tt <= 1)
    d = w+ss[..., None]*u-tt[..., None]*v
    best = np.where(interior, np.sum(d*d, axis=-1), np.inf)
    for svalue in [0., 1.]:
        tvalue = np.clip((ee+bb*svalue)/np.maximum(cc, 1e-30), 0., 1.)
        d = w+svalue*u-tvalue[..., None]*v
        best = np.minimum(best, np.sum(d*d, axis=-1))
    for tvalue in [0., 1.]:
        svalue = np.clip((bb*tvalue-dd)/np.maximum(aa, 1e-30), 0., 1.)
        d = w+svalue[..., None]*u-tvalue*v
        best = np.minimum(best, np.sum(d*d, axis=-1))
    return best

class Geometry:
    def __init__(self, points, triangles):
        self.points = np.asarray(points, dtype=float)
        self.faces = np.asarray(triangles, dtype=int)
        self.triangles = self.points[self.faces]
        edges = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]],
                                        self.faces[:, [2, 0]]]), axis=1)
        self.edge_indices = np.unique(edges, axis=0)
        self.edges = self.points[self.edge_indices]
        self.bounds = np.array([self.points.min(0), self.points.max(0)])
        self.hull_vertices = np.unique(ConvexHull(self.points).vertices)

    def world(self, p, q):
        return Geometry.from_transformed(self, rotation(q), np.asarray(p))

    @classmethod
    def from_transformed(cls, source, r, p):
        obj = object.__new__(cls)
        obj.points = source.points@r.T+p
        obj.faces = source.faces
        obj.triangles = obj.points[obj.faces]
        obj.edge_indices = source.edge_indices
        obj.edges = obj.points[obj.edge_indices]
        obj.bounds = np.array([obj.points.min(0), obj.points.max(0)])
        obj.hull_vertices = source.hull_vertices
        return obj

def geometry(stage, root, body=None, visual_only=True):
    """Read actual leaf mesh vertices in the owning rigid body's local frame."""
    body = body or root
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body)).GetInverse()
    points, faces = [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if visual_only and ("/Colliders/" in str(prim.GetPath()) or
                            UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"):
            continue
        mesh = UsdGeom.Mesh(prim)
        matrix = cache.GetLocalToWorldTransform(prim)*inverse
        offset = len(points)
        points.extend([list(matrix.Transform(Gf.Vec3d(*v))) for v in mesh.GetPointsAttr().Get()])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get()); cursor = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = indices[cursor:cursor+count]; cursor += count
            faces.extend([(offset+polygon[0], offset+polygon[i], offset+polygon[i+1])
                          for i in range(1, count-1)])
    if not points or not faces:
        raise ValueError("Actual mesh geometry missing: "+root)
    return Geometry(points, faces)

def mesh_distance(a, b, threshold=.1):
    """Certified threshold check; an overlapping AABB alone never fails clearance."""
    lower = box_distance(a.bounds, b.bounds)
    if lower >= threshold:
        return True, lower, "AABB lower bound"
    # An actual surface vertex supplies a rigorous close-distance witness.
    witness = float(np.sqrt(point_triangles(a.points[a.hull_vertices], b.triangles).min()))
    if witness < threshold:
        return False, witness, "actual mesh vertex witness"
    reverse = float(np.sqrt(point_triangles(b.points[b.hull_vertices], a.triangles).min()))
    if reverse < threshold:
        return False, reverse, "actual road vertex witness"
    if edges_triangles_intersect(a.edges, b.triangles) or edges_triangles_intersect(b.edges, a.triangles):
        return False, 0., "actual mesh intersection"
    distance = min(witness, reverse, float(np.sqrt(edge_distances(a.edges, b.edges).min())))
    return distance >= threshold, distance, "actual mesh features"

# Allow sub-scale coasting after the first stationary window.
FINAL_RETENTION_M = .002


class BodyWindow:
    """241 fixed-corner samples give exactly 240 intervals = 0.5 s at 480 Hz."""
    def __init__(self, hz, duration=.5, tolerance=.0005):
        self.intervals = int(round(hz*duration))
        if abs(self.intervals/hz-duration) > 1e-12:
            raise ValueError("Stop window must contain an integral number of physics intervals")
        self.values = deque(maxlen=self.intervals+1)
        self.tolerance = tolerance
        self.max_range_m = None

    def reset(self):
        self.values.clear(); self.max_range_m = None

    def add(self, fixed_corners):
        self.values.append(np.asarray(fixed_corners).copy())
        if len(self.values) == self.intervals+1:
            span = np.ptp(np.asarray(self.values), axis=0)
            self.max_range_m = float(np.max(np.linalg.norm(span, axis=1)))
        return self.ready

    @property
    def ready(self):
        return self.max_range_m is not None and self.max_range_m <= self.tolerance


class Validator:
    def __init__(self, runtime):
        import omni.physx
        from pxr import PhysicsSchemaTools
        from isaacsim.core.experimental.prims import RigidPrim
        self.runtime, self.stage, self.metadata = runtime, runtime.stage, runtime.meta
        self.hz = int(self.metadata["physics_hz"]); self.dt = 1/self.hz
        from .configuration import experiment_settings
        self.experiment = experiment_settings(self.metadata["experiment"])
        if self.experiment != experiment_settings(self.metadata["configuration"]["task"]["experiment"]):
            raise ValueError("Native scene experiment metadata differs from the run configuration")
        self.heights = self.experiment["heights_m"]
        self.repeats_per_height = self.experiment["repeats_per_height"]
        if self.repeats_per_height != 1:
            raise ValueError("Expected one measured run per ramp height")
        self.ntrials = len(self.heights)
        self.trial_criteria = ("gate_in_slot", "start_wait", "gate_lift", "hands_clear_wait")
        self.score_weights = {"support_locked": .75/len(self.heights),
                              **{key: 2.25/self.ntrials for key in self.trial_criteria},
                              "final_track": .25}
        self.entry = np.asarray(self.metadata["track"]["entry_world_m"])
        self.direction = np.asarray(self.metadata["track"]["direction_world"])
        self.direction /= np.linalg.norm(self.direction)
        self.cart = self.metadata["cart"]; self.ramp = self.metadata["ramp"]
        self.arms = self.metadata["robot"]["arms"]
        self.robot_root = self.metadata["robot"]["root"]
        self.cart_paths = [self.cart["body"], *self.cart["wheels"]]
        self.hand_paths = {side: [arm["hand"], *arm["fingers"]] for side, arm in self.arms.items()}
        paths = list(self.ramp["bodies"].values())+self.cart_paths+sum(self.hand_paths.values(), [])
        self.bodies = RigidPrim(list(dict.fromkeys(paths)))
        self.paths = list(self.bodies.paths); self.indices = {p: i for i, p in enumerate(self.paths)}
        if set(self.paths) != set(paths):
            raise ValueError("Native body batch does not match the prepared scene")
        self.cart_geometry = geometry(self.stage, self.cart["body"])
        lo, hi = self.cart_geometry.bounds
        self.body_local_corners = np.array([[x, y, z] for x in [lo[0], hi[0]]
                                           for y in [lo[1], hi[1]] for z in [lo[2], hi[2]]])
        self.hand_geometry = {p: geometry(self.stage, p) for p in sum(self.hand_paths.values(), [])}
        self.roads = []
        for key, path in self.ramp["running_meshes"].items():
            owner = self.ramp["bodies"]["Ramp" if key == "main" else key.capitalize()]
            self.roads.append((path, owner, geometry(self.stage, path, owner)))
        path = self.metadata["track"]["running_mesh"]
        self.roads.append((path, None, geometry(self.stage, path, "/World")))
        self.main = next(row for row in self.roads if row[1] == self.ramp["bodies"]["Ramp"])
        # The gate blade, rather than a gripping stem, defines the upstream stop face.
        blade = next((p for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.ramp["bodies"]["Gate"]))
                      if p.GetName() == "Release_Blade"), None)
        if blade is None:
            raise ValueError("Release gate blade missing")
        self.blade_geometry = geometry(self.stage, str(blade.GetPath()), self.ramp["bodies"]["Gate"])
        self.global_window = BodyWindow(self.hz)
        self.stop_window = BodyWindow(self.hz)
        self._decode = PhysicsSchemaTools.intToSdfPath
        self._subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
        self._touch = {}; self._pending = []; 
        self.contact_errors = []; self.failures = []; self.last_row = None
        self._last_step = -1
        self.is_stopped = False; self.completed_trials = 0; self.completion_time_s = None
        self.group_unlocked = [False]*len(self.heights); self.group_locked = [False]*len(self.heights)
        self.group_lock_time = [None]*len(self.heights)
        self._pin_contact_seen = self._pin_withdrawn = False
        self._locked_group = self._rolling_group = None
        self.minimum_pin_q_m = math.inf
        self.maximum_release_height_m = -math.inf
        self._initial_lock_candidate = False; self.initial_support = None
        self.trials = [self._trial(i) for i in range(self.ntrials)]
        self.final_track = {"held": False, "time_s": None, "stop_time_s": None}
        self._final_stop_corners = None
        self._initial_stage = self.stage.GetRootLayer().identifier

    def _trial(self, i):
        return {"index": i+1, "height_m": self.heights[i//self.repeats_per_height],
                "placement": None, "grasp_seen": False,
                "wait_start_s": None, "wait_2s_s": None, "release_s": None, "cart_released_at_s": None,
                "lift_done_s": None, "stop_s": None, "clear_start_s": None,
                "stroke_origin_m": None, "stroke_max_xy_m": 0.,
                "push_contact_count": 0, "support_held_during_roll": True, "stop_body_range_m": None,
                "distance_m": None, "front_world_m": None,
                "score": {"gate_in_slot": False, "start_wait": False,
                          "gate_lift": False, "hands_clear_wait": False}}

    def _fail(self, value):
        if value not in self.failures:
            self.failures.append(value)

    def _on_contact(self, headers, data):
        try:
            step = int(self.runtime.steps)+1
            for header in headers:
                a, b = str(self._decode(header.actor0)), str(self._decode(header.actor1))
                robot_contact = under(a, self.robot_root) or under(b, self.robot_root)
                car_contact = any(under(x, self.cart["root"]) for x in [a, b])
                if not robot_contact and not car_contact:
                    continue
                point_count = int(header.num_contact_data)
                datums = [data[j] for j in range(header.contact_data_offset,
                                                header.contact_data_offset+point_count)]
                impulses = np.asarray([datum.impulse for datum in datums], dtype=float).reshape(-1, 3)
                magnitude = float(np.linalg.norm(impulses, axis=1).sum())
                points = []
                if magnitude != 0.:
                    for datum, impulse in zip(datums, impulses):
                        points.append({"impulse_Ns": impulse.tolist(), "position_m": np.asarray(datum.position, dtype=float).tolist(),
                                       "normal": np.asarray(datum.normal, dtype=float).tolist(), "separation_m": float(datum.separation)})
                row = {"step": step, "time_s": step*self.dt, "actor0": a, "actor1": b,
                       "collider0": str(self._decode(header.collider0)),
                       "collider1": str(self._decode(header.collider1)),
                       "type": str(header.type), "impulse_magnitude_Ns": magnitude,
                       "point_count": point_count,
                       "point_detail": "zero-impulse detail omitted" if magnitude == 0. else "full",
                       "points": points}
                if not np.isfinite(magnitude):
                    self.contact_errors.append("nonfinite contact impulse")
                self._pending.append(row)
        except Exception as exc:
            self.contact_errors.append(repr(exc))

    def _consume_contacts(self):
        objects = {"car": self.cart["root"], **self.ramp["bodies"]}
        for row in self._pending:
            if row["impulse_magnitude_Ns"] <= 0.:
                continue
            a, b, t = row["actor0"], row["actor1"], row["time_s"]
            for target, root in objects.items():
                other = b if under(a, root) else a if under(b, root) else None
                if other is None:
                    continue
                for side, arm in self.arms.items():
                    if under(other, arm["root"]):
                        self._touch[(target, side, "any")] = t
                    for i, finger in enumerate(arm["fingers"]):
                        if under(other, finger):
                            self._touch[(target, side, i)] = t
            if self._rolling_group is not None:
                trial = self.trials[self._rolling_group]
                if trial["release_s"] is not None and trial["stop_s"] is None:
                    if ((under(a, self.cart["root"]) and under(b, self.robot_root)) or
                        (under(b, self.cart["root"]) and under(a, self.robot_root))):
                        trial["push_contact_count"] += 1
                        trial["score"]["gate_lift"] = False
        self._pending.clear()

    def _bilateral(self, target, time_s, side=None):
        sides = [side] if side else list(self.arms)
        return any(all(self._touch.get((target, s, i), -math.inf) >= time_s-.04
                       for i in [0, 1]) for s in sides)

    def _car_touched(self, time_s):
        return any(self._touch.get(("car", side, "any"), -math.inf) >= time_s-1.5*self.dt
                   for side in self.arms)

    def _native(self):
        p, q = self.bodies.get_world_poses(); v, w = self.bodies.get_velocities()
        values = [array(x) for x in [p, q, v, w]]
        if not all(np.all(np.isfinite(x)) for x in values):
            self._fail("nonfinite native rigid state")
        return {path: tuple(x[i] for x in values) for path, i in self.indices.items()}

    def _clearance(self, states):
        roads = [(path, owner, mesh, mesh if owner is None else mesh.world(*states[owner][:2]))
                 for path, owner, mesh in self.roads]
        result = {}
        for side, paths in self.hand_paths.items():
            clear, value, method = True, math.inf, "AABB lower bound"
            for path in paths:
                hand = self.hand_geometry[path].world(*states[path][:2])
                for road_path, owner, local_road, road in roads:
                    # Both complete meshes remain enclosed after the same rigid
                    # change of coordinates. A separated road-frame AABB pair
                    # therefore certifies clearance even when world AABBs overlap.
                    if owner is not None and box_distance(hand.bounds, road.bounds) < .1:
                        road_p, road_q = states[owner][:2]
                        points = (hand.points-road_p)@rotation(road_q)
                        bounds = np.array([points.min(0), points.max(0)])
                        lower = box_distance(bounds, local_road.bounds)
                    else:
                        lower = 0.
                    if lower >= .1:
                        ok, distance, kind = True, lower, "road-frame AABB lower bound"
                    else:
                        ok, distance, kind = mesh_distance(hand, road)
                    if distance < value:
                        value, method = distance, kind
                    if not ok:
                        clear = False
                        break
                if not clear:
                    break
            result[side] = {"clear": clear, "distance_bound_m": value, "method": method}
        return result


    def _read_row(self, expert):
        states = self._native()
        p, q, v, w = states[self.cart["body"]]
        r = rotation(q)
        body_corners = self.body_local_corners@r.T+p
        points = self.cart_geometry.points@r.T+p
        forward = points@self.direction
        front_index = int(np.argmax(forward))
        front = points[front_index]
        body_range_ready = self.global_window.add(body_corners)
        ramp_path = self.ramp["bodies"]["Ramp"]
        rp, rq = states[ramp_path][:2]
        main_mesh = self.main[2]
        normal = rotation(rq)[:, 2]
        plane_point = rp+rotation(rq)@np.array([0., 0., main_mesh.bounds[1, 2]])
        x = self.ramp["release_center_x_m"]; y = self.entry[1]
        surface_z = float(plane_point[2]-(normal[0]*(x-plane_point[0])+normal[1]*(y-plane_point[1]))/normal[2])
        slider = states[self.ramp["bodies"]["Slider"]][0]
        pin = states[self.ramp["bodies"]["LockPin"]][0]
        gate_p, gate_q = states[self.ramp["bodies"]["Gate"]][:2]
        blade = self.blade_geometry.world(gate_p, gate_q)
        gate_face_x = float(np.min(blade.points[:, 0]))
        wheel_distances = [float((states[path][0]-plane_point)@normal) for path in self.cart["wheels"]]
        wheel_local = [(states[path][0]-rp)@rotation(rq) for path in self.cart["wheels"]]
        supported = all(abs(d-self.cart["outer_wheel_radius_m"]) <= .002 and
                        np.all(v[:2] >= main_mesh.bounds[0, :2]-.0002) and
                        np.all(v[:2] <= main_mesh.bounds[1, :2]+.0002)
                        for d, v in zip(wheel_distances, wheel_local))
        qrobot = array(self.runtime.system.get_dof_positions()).ravel()
        qvel = array(self.runtime.system.get_dof_velocities()).ravel()
        qwheel = array(self.runtime.cart_system.get_dof_positions()).ravel()
        qdot = array(self.runtime.cart_system.get_dof_velocities()).ravel()
        openings = {side: float(np.sum(qrobot[self.metadata["robot"]["indices"][side]["fingers"]]))
                    for side in self.arms}
        gate_position_q = float(gate_p[2]-slider[2])
        # Include the physical tick on which an armed gate first clears the slot.
        armed_release = (self._locked_group is not None and gate_position_q > .001
                         and self.trials[self._locked_group]["release_s"] is None
                         and self.trials[self._locked_group]["placement"] is not None)
        clearance_evaluated = (self._rolling_group is not None or armed_release
                               or self.trials[-1]["stop_s"] is not None)
        if clearance_evaluated:
            clearances = self._clearance(states)
            both_hands_clear = all(item["clear"] for item in clearances.values())
        else:
            clearances = {side: {"clear": None, "distance_bound_m": None,
                                 "method": "not_evaluated"} for side in self.arms}
            both_hands_clear = None
        row = {"step": int(self.runtime.steps), "time_s": self.runtime.steps*self.dt,
               "phase": str(getattr(expert, "phase", "unspecified")),
               "trial_index": (self._rolling_group + 1) if self._rolling_group is not None else None,
               "body_position_m": p.tolist(), "body_quaternion_wxyz": q.tolist(),
               "body_linear_velocity_mps": v.tolist(), "body_angular_velocity_radps": w.tolist(),
               "front_world_m": front.tolist(), "front_distance_m": float((front-self.entry)@self.direction),
               "body_window_ready": body_range_ready, "body_window_range_m": self.global_window.max_range_m,
               "wheel_q_rad": qwheel.tolist(), "wheel_qdot_radps": qdot.tolist(),
               "wheel_rim_speed_mps": (np.abs(qdot)*self.cart["outer_wheel_radius_m"]).tolist(),
               "release_height_m": surface_z-self.entry[2], "support_q_m": float(slider[2]-self.entry[2]-.018),
               "pin_q_m": float(pin[1]-slider[1]), "gate_q_m": gate_position_q,
               "gate_position_m": gate_p.tolist(), "gate_face_x_m": gate_face_x,
               "start_front_error_m": float(front[0]-gate_face_x),
               "wheels_on_start_plane": supported, "wheel_plane_distances_m": wheel_distances,
               "gripper_openings_m": openings,
               "hand_poses": {path: {"position_m": states[path][0].tolist(),
                                    "quaternion_wxyz": states[path][1].tolist()}
                              for path in sum(self.hand_paths.values(), [])},
               "road_body_poses": {path: {"position_m": states[path][0].tolist(),
                                         "quaternion_wxyz": states[path][1].tolist()}
                                   for path in dict.fromkeys(owner for _, owner, _ in self.roads if owner)},
               "hand_clearance": clearances,
               "hand_clearance_evaluated": clearance_evaluated,
               "both_hands_clear": both_hands_clear,
               "car_robot_contact": self._car_touched(self.runtime.steps*self.dt),
               "post_clear_stop_window_range_m": self.stop_window.max_range_m}
        if self.runtime.steps % (self.hz//24) == 0:
            row["robot_q_rad"] = qrobot.tolist(); row["robot_qdot_radps"] = qvel.tolist()
        return row, body_corners


    def _locked_height(self, row):
        if abs(row["pin_q_m"]) > .001:
            return None
        return next((i for i, height in enumerate(self.heights)
                     if abs(row["release_height_m"] - height) <= .001), None)

    def _observe_lock(self, row):
        t = row["time_s"]
        group = self._locked_height(row)
        self.minimum_pin_q_m = min(self.minimum_pin_q_m, row["pin_q_m"])
        self.maximum_release_height_m = max(self.maximum_release_height_m, row["release_height_m"])
        pin_grasp = self._bilateral("LockPin", t)
        if abs(row["pin_q_m"]) <= .001 and not self._pin_withdrawn:
            self._pin_contact_seen = pin_grasp
        elif pin_grasp:
            self._pin_contact_seen = True
        if row["pin_q_m"] <= -.029:
            self._locked_group = None
            self._pin_withdrawn |= self._pin_contact_seen
        if group is not None and self._pin_withdrawn:
            self._locked_group = group if group > 0 else None
            if group > 0:
                self.group_unlocked[group] = True
                self.group_locked[group] = True
                self.group_lock_time[group] = t
            self._pin_withdrawn = self._pin_contact_seen = False
        return group if group == self._locked_group else None

    @staticmethod
    def _clear_start(trial, *, clear_grasp=False):
        trial.update(wait_start_s=None, wait_2s_s=None)
        if clear_grasp:
            trial["grasp_seen"] = False

    @staticmethod
    def _valid_roll(trial):
        return bool(trial["score"]["gate_lift"] and trial["score"]["hands_clear_wait"]
                    and trial["support_held_during_roll"])

    @staticmethod
    def _cart_at_start(row):
        return (abs(row["start_front_error_m"]) <= .002 and
                row["wheels_on_start_plane"] and not row["car_robot_contact"])

    def _stage_cart(self, group, row):
        trial = self.trials[group]
        t = row["time_s"]
        gate_seated = abs(row["gate_q_m"]) <= .001
        grasp = self._bilateral("car", t)
        if trial["release_s"] is not None:
            final_disturbed = group == self.ntrials - 1 and self.final_track.get("disturbed_after_stop")
            if not (gate_seated and grasp and (not self._valid_roll(trial) or final_disturbed)):
                return
            replacement = self._trial(group)
            replacement["placement"] = trial["placement"]
            replacement["cart_released_at_s"] = trial["cart_released_at_s"]
            for key in ("gate_in_slot", "start_wait"):
                replacement["score"][key] = trial["score"][key]
            self.trials[group] = trial = replacement
            if final_disturbed:
                self.final_track = {"held": False, "time_s": None, "stop_time_s": None}
                self._final_stop_corners = None
        trial["grasp_seen"] |= grasp
        at_start = self._cart_at_start(row)
        if gate_seated:
            if trial["placement"] is not None:
                return
            if not (trial["grasp_seen"] and at_start):
                self._clear_start(trial)
                return
            if trial["wait_start_s"] is None:
                trial["wait_start_s"] = t
            if t - trial["wait_start_s"] >= 2. - 1e-10:
                trial["wait_2s_s"] = t
                trial["placement"] = {
                    "wait_started_at_s": trial["wait_start_s"],
                    "source": "native rigid poses, robot articulation DOFs and physical finger contacts",
                    "time_s": t, "gate_q_m": row["gate_q_m"],
                    "gate_position_m": list(row["gate_position_m"]),
                    "pin_q_m": row["pin_q_m"], "release_height_m": row["release_height_m"],
                    "start_front_error_m": row["start_front_error_m"],
                    "wheels_on_start_plane": bool(row["wheels_on_start_plane"]),
                    "right_gripper_opening_m": row["gripper_openings_m"]["right"],
                    "car_robot_contact": bool(row["car_robot_contact"]),
                    "physical_cart_grasp_seen": bool(trial["grasp_seen"])}
                trial["score"]["gate_in_slot"] = True
                trial["score"]["start_wait"] = True
                if group == 0 and not self.group_locked[0]:
                    self.group_locked[0] = True
                    self.group_lock_time[0] = t
        elif trial["placement"] is not None and row["gate_q_m"] > .001:
            self._rolling_group = group
            trial["release_s"] = t
            trial["release_front_distance_m"] = row["front_distance_m"]
            trial["stroke_origin_m"] = list(trial["placement"]["gate_position_m"])
            # Check for rest while the opening gate can still hold the cart.
            trial["release_from_rest"] = None
            trial["release_at_start"] = bool(at_start)
            trial["release_height_error_m"] = abs(row["release_height_m"] - trial["height_m"])
            self.stop_window.reset()
            self.is_stopped = False

    def _observe_roll(self, group, row, corners):
        rolling = self._rolling_group
        trial = self.trials[rolling]
        t = row["time_s"]
        if group != rolling or (trial["lift_done_s"] is None and abs(row["gate_q_m"]) <= .001):
            trial["support_held_during_roll"] &= group == rolling
            self._rolling_group = None
            self.stop_window.reset()
            self.is_stopped = False
            return
        if trial["lift_done_s"] is None:
            if trial["release_from_rest"] is None:
                if not self._cart_at_start(row):
                    trial["release_from_rest"] = False
                elif row["body_window_ready"]:
                    trial["release_from_rest"] = True
            delta = np.asarray(row["gate_position_m"]) - np.asarray(trial["stroke_origin_m"])
            trial["stroke_max_xy_m"] = max(trial["stroke_max_xy_m"], float(np.linalg.norm(delta[:2])))
            if abs(delta[2] - .05) <= .001 and trial["stroke_max_xy_m"] <= .001:
                trial["lift_done_s"] = t
                trial["score"]["gate_lift"] = bool(trial["release_from_rest"] and
                    not trial["push_contact_count"] and trial["release_at_start"] and trial["release_height_error_m"] <= .001)
        if (trial["cart_released_at_s"] is None
                and trial["release_at_start"] and trial["release_from_rest"]
                and row["gate_q_m"] > .001 and row["start_front_error_m"] > .002
                and row["front_distance_m"] - trial["release_front_distance_m"] > .002
                and not row["car_robot_contact"] and not trial["push_contact_count"]):
            trial["cart_released_at_s"] = t
        if trial["lift_done_s"] is None:
            return
        if row["both_hands_clear"] and not row["car_robot_contact"]:
            if trial["clear_start_s"] is None:
                trial["clear_start_s"] = t
                self.stop_window.reset()
            self.is_stopped = self.stop_window.add(corners)
            row["post_clear_stop_window_range_m"] = self.stop_window.max_range_m
        else:
            trial["clear_start_s"] = None
            self.stop_window.reset()
            self.is_stopped = False
        if self.is_stopped:
            trial.update(stop_s=t, stop_body_range_m=self.stop_window.max_range_m,
                         distance_m=row["front_distance_m"], front_world_m=row["front_world_m"])
            trial["score"]["hands_clear_wait"] = not trial["push_contact_count"]
            self._rolling_group = None
            self.stop_window.reset()



    def sample(self, expert=None):
        step = int(self.runtime.steps)
        if step == self._last_step:
            return self.last_row
        if self._last_step >= 0 and step != self._last_step+1:
            self._fail("missing physical state samples")
        if self._last_step < 0 and step != 0:
            self._fail("missing step zero")
        if self.stage.GetRootLayer().identifier != self._initial_stage:
            self._fail("stage replaced during continuous experiment")
        self._consume_contacts()
        row, corners = self._read_row(expert)
        t = row["time_s"]
        if step == 0:
            self._initial_lock_candidate = bool(
                abs(row["pin_q_m"]) <= .001 and abs(row["release_height_m"]-self.heights[0]) <= .001)
            self.initial_support = {"time_s": t, "pin_q_m": row["pin_q_m"],
                                    "release_height_m": row["release_height_m"],
                                    "locked_candidate": self._initial_lock_candidate}
            if self._initial_lock_candidate:
                self._locked_group = 0
        group = self._observe_lock(row)
        for i, trial in enumerate(self.trials):
            if i != group and trial["release_s"] is None:
                self._clear_start(trial, clear_grasp=True)
        if self._rolling_group is None and group is not None:
            self._stage_cart(group, row)
        if self._rolling_group is not None:
            self._observe_roll(group, row, corners)
        self.completed_trials = sum(trial["stop_s"] is not None for trial in self.trials)
        if self.trials[-1]["stop_s"] is not None:
            if self._final_stop_corners is None:
                self._final_stop_corners = np.asarray(corners).copy()
                self.final_track.update(
                    stop_time_s=self.trials[-1]["stop_s"],
                    stop_body_position_m=list(row["body_position_m"]),
                    stop_body_quaternion_wxyz=list(row["body_quaternion_wxyz"]))
            displacement = float(np.max(np.linalg.norm(
                np.asarray(corners)-self._final_stop_corners, axis=1)))
            maximum_displacement = max(
                self.final_track.get("maximum_corner_displacement_from_stop_m", 0.), displacement)
            touched = self.final_track.get("robot_contact_after_stop", False) or row["car_robot_contact"]
            disturbed = touched or maximum_displacement > FINAL_RETENTION_M
            held = bool(not disturbed and row["body_window_ready"] and row["both_hands_clear"])
            self.final_track.update(
                held=held, disturbed_after_stop=disturbed, robot_contact_after_stop=bool(touched),
                maximum_corner_displacement_from_stop_m=maximum_displacement,
                body_rest_ready=bool(row["body_window_ready"]),
                both_hands_clear=bool(row["both_hands_clear"]),
                car_robot_contact=bool(row["car_robot_contact"]))
            if held:
                if self.final_track["time_s"] is None:
                    self.final_track["time_s"] = t
            else:
                self.final_track["time_s"] = None
            self.is_stopped = bool(row["body_window_ready"])
        if self.score == 10. and not self.failures and not self.contact_errors:
            if self.completion_time_s is None:
                self.completion_time_s = t
        else:
            self.completion_time_s = None
        self._last_step = step; self.last_row = row
        row["completed_trials"] = self.completed_trials
        row["score"] = self.score
        row["is_stopped"] = self.is_stopped
        return row

    @property
    def score(self):
        score = self.score_weights["support_locked"]*sum(self.group_locked)
        for criterion in self.trial_criteria:
            score += self.score_weights[criterion]*sum(t["score"][criterion] for t in self.trials)
        return score+self.score_weights["final_track"]*int(self.final_track["held"])

    def close(self):
        self._subscription = None

