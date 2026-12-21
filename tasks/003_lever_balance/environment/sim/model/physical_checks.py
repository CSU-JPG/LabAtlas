"""Read-only task verdict from rigid-body state, hook geometry and contact history."""

import math

import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from . import scene


def _array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value, dtype=float)


def _state(view):
    p, q = view.get_world_poses()
    v, w = view.get_velocities()
    p, q, v, w = [_array(a)[0] for a in (p, q, v, w)]
    return p, q, v, w, Rotation.from_quat(np.roll(q, -1))


def _under(path, root):
    return path == root or path.startswith(root + "/")


def _distance(a, b):
    return float(np.linalg.norm(np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0)))


def _support_interval_stats(intervals, start, end):
    """Integrate 50 ms contact-memory intervals in physical seconds, not state rows."""
    if start is None or end <= start:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    duration = end - start
    covered = 0.0
    cursor = start
    maximum_gap = 0.0

    for begin, stop in intervals:
        if stop <= start:
            continue
        if begin >= end:
            break
        left, right = max(start, begin), min(end, stop)
        if right <= left:
            continue
        maximum_gap = max(maximum_gap, left - cursor)
        covered += max(0.0, right - max(cursor, left))
        cursor = max(cursor, right)

    tail_gap = max(0.0, end - cursor)
    maximum_gap = max(maximum_gap, tail_gap)
    return (
        min(1.0, max(0.0, covered / duration)),
        maximum_gap,
        tail_gap,
        covered,
        duration,
    )


class Validator:
    ANGLE_DEG = 1.0
    ANGULAR_SPEED_DEG_S = 0.5
    LOAD_SPEED_M_S = 0.005
    NET_MOMENT_NM = 0.002
    LOAD_MOMENT_RELATIVE = 0.02
    OBSERVE_S = 3.0
    LIFT_M = 0.08
    HAND_CLEARANCE_M = 0.02
    CONTACT_MEMORY_S = 0.05
    SUPPORT_COVERAGE = 0.90
    SUPPORT_MAX_GAP_S = 0.20
    NATURAL_TILT_MIN_DEG = 40.0
    NATURAL_TILT_MAX_DEG = 46.0
    INITIAL_UPRIGHT_DEG = 5.0
    HIGH_RATE_PHASE_PREFIXES = ("free_tilt", "left_relevel")

    def __init__(self, stage, expert):
        self.stage, self.expert = stage, expert
        self.names = [
            "Beam",
            "HangerLeft",
            "HangerRight",
            "BalanceNutLeft",
            "BalanceNutRight",
            "Mass0",
            "Mass1",
        ]

        self.paths = {
            n: scene.BASE + ("/" if n.startswith("Mass") else "/Lever/") + n
            for n in self.names
        }
        self.views = {n: RigidPrim(p) for n, p in self.paths.items()}
        self.stand = RigidPrim(scene.BASE + "/Lever/Stand")
        self.prim = {n: stage.GetPrimAtPath(p) for n, p in self.paths.items()}
        self.mass_api = {n: UsdPhysics.MassAPI(p) for n, p in self.prim.items()}

        joint = UsdPhysics.RevoluteJoint(
            stage.GetPrimAtPath(scene.BASE + "/Lever/Joints/Pivot")
        )
        self.anchor_local = np.asarray(joint.GetLocalPos0Attr().Get(), dtype=float)
        grav = UsdPhysics.Scene(stage.GetPrimAtPath(scene.PHYSICS_SCENE_PATH))

        direction = np.asarray(grav.GetGravityDirectionAttr().Get(), dtype=float)
        self.gravity = (
            direction / np.linalg.norm(direction) * grav.GetGravityMagnitudeAttr().Get()
        )

        self.eye_local = np.asarray(
            stage.GetPrimAtPath(scene.BASE + "/Lever")
            .GetAttribute("lever:eyeOffset")
            .Get(),
            dtype=float,
        )
        self.eye_radius = (
            float(
                stage.GetPrimAtPath(scene.BASE + "/Lever")
                .GetAttribute("lever:eyeClearDiameter")
                .Get()
            )
            / 2
        )

        self.hand_paths = [
            [
                expert.metadata["arms"][s][k]
                for k in ["hand", "left_finger", "right_finger"]
            ]
            for s in ["left", "right"]
        ]
        self.hand_views = [[expert.hands[i], *expert.fingers[i]] for i in range(2)]

        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "render", "guide"], False, True
        )
        self.bounds = {}
        for path in list(self.paths.values()) + sum(self.hand_paths, []):
            box = cache.ComputeUntransformedBound(
                stage.GetPrimAtPath(path)
            ).ComputeAlignedBox()
            if box.IsEmpty():
                raise ValueError("No physical/visual bound for " + path)
            self.bounds[path] = np.array(
                [box.GetCorner(i) for i in range(8)], dtype=float
            )

        self.platform_path = scene.BASE + "/Lever/Stand/SM_base"
        base_prim = stage.GetPrimAtPath(self.platform_path)
        if not base_prim:
            raise ValueError("Initial standing support missing: " + self.platform_path)
        base_box = cache.ComputeWorldBound(base_prim).ComputeAlignedBox()
        self.platform_bounds = np.array(
            [base_box.GetMin(), base_box.GetMax()], dtype=float
        )

        self.initial_configuration = None
        self.hook_segments = []
        self.hook_heights = []
        xf = UsdGeom.XformCache()
        for i in range(2):
            root = self.prim["Mass" + str(i)]
            inverse = xf.GetLocalToWorldTransform(root).GetInverse()
            segments = []
            for p in Usd.PrimRange(root):
                if not p.IsA(UsdGeom.Capsule):
                    continue
                capsule = UsdGeom.Capsule(p)
                axis = {"X": 0, "Y": 1, "Z": 2}[capsule.GetAxisAttr().Get()]
                half = np.zeros(3)
                half[axis] = capsule.GetHeightAttr().Get() / 2
                matrix = xf.GetLocalToWorldTransform(p) * inverse
                a = np.asarray(matrix.Transform(Gf.Vec3d(*(-half))), dtype=float)
                b = np.asarray(matrix.Transform(Gf.Vec3d(*half)), dtype=float)
                segments.append((a, b, float(capsule.GetRadiusAttr().Get())))
            if not segments:
                raise ValueError(
                    "Hook collision geometry missing for " + str(root.GetPath())
                )
            self.hook_segments.append(segments)
            self.hook_heights.append(max(max(a[2], b[2]) + r for a, b, r in segments))

        self.rows, self.contact_rows = [], []
        self.contact_cursor = 0
        self.last_step = -1
        self.last_touch = {}
        self.support_intervals = [[], []]
        self.initial = None
        self.initial_ok = False
        self.transfers = [
            dict(
                start_s=None,
                lifted_s=None,
                hooked_s=None,
                released_s=None,
                max_rise_m=0.0,
                support_samples=0,
                support_good_samples=0,
                support_max_gap_s=0.0,
                support_gap_s=0.0,
                hook_contact_s=None,
            )
            for _ in range(2)
        ]

        self.unbalanced_stage = {
            "free_start_s": None,
            "free_start_state": None,
            "free_reached_s": None,
            "free_reached_state": None,
            "last_free_sample_s": None,
            "maximum_natural_tilt_deg": 0.0,
            "maximum_natural_tilt_state": None,
            "left_contact_start_s": None,
            "left_contact_record": None,
            "left_before_contact_state": None,
            "left_first_contact_state": None,
            "relevel_complete_s": None,
            "relevel_complete_state": None,
            "relevel_support_coverage": 0.0,
            "relevel_support_max_gap_s": 0.0,
            "right_beam_contact_during_relevel": False,
        }

        self.handoff_s = self.operator_exit_s = self.support_exit_s = None
        self.stable_start_s = self.success_time_s = None
        self.max_stable_s = 0.0
        self.observe_enabled = False
        self.observation_start_state = None

        self.sample()

    def begin_free_observation(self):
        """Arm the 3 s window only after both real palms reach the withdrawal region."""

        row = self.sample(force=True)
        t = float(self.expert.steps * scene.DT)
        states = {n: _state(v) for n, v in self.views.items()}
        apparatus = [self._world_bound(self.paths[n], v) for n, v in states.items()]
        hands = [[_state(v) for v in hand] for hand in self.hand_views]
        hand_bounds = [
            [self._world_bound(p, v) for p, v in zip(paths, values)]
            for paths, values in zip(self.hand_paths, hands)
        ]
        clearance = [
            min(_distance(a, b) for a in hand for b in apparatus)
            for hand in hand_bounds
        ]
        palms = [h[0][0] for h in hands]
        task_palms = [scene.task_local(p) for p in palms]
        in_rest = [
            bool(
                task_palms[0][0] <= -0.30
                and task_palms[0][1] <= -0.15
                and task_palms[0][2] >= 0.50
            ),
            bool(
                task_palms[1][0] >= 0.30
                and task_palms[1][1] <= -0.15
                and task_palms[1][2] >= 0.50
            ),
        ]

        no_contact = all(not self._recent(("apparatus", h), t) for h in range(2))

        checks = {
            "sample_both_hands_clear": bool(row["criteria"]["both_hands_clear"]),
            "sample_no_recent_hand_contact": bool(
                row["criteria"]["no_recent_hand_contact"]
            ),
            "both_hands_clear": bool(min(clearance) >= self.HAND_CLEARANCE_M),
            "no_recent_hand_contact": bool(no_contact),
            "left_palm_in_rest_region": in_rest[0],
            "right_palm_in_rest_region": in_rest[1],
        }

        passed = bool(all(checks.values()))
        self.observe_enabled = False
        self.stable_start_s = self.success_time_s = None
        self.max_stable_s = 0.0
        self.observation_start_state = {
            "time_s": t,
            "step": int(self.expert.steps),
            "gate_passed": passed,
            "actual_palm_positions_world_m": [p.tolist() for p in palms],
            "actual_palm_positions_task_m": [p.tolist() for p in task_palms],
            "rest_region_frame": "task",
            "task_offset_world_m": scene.TASK_OFFSET.tolist(),
            "actual_hand_and_finger_positions_world_m": [
                [v[0].tolist() for v in h] for h in hands
            ],
            "actual_hand_clearance_m": clearance,
            "checks": checks,
            "rest_region_m": {
                "left_x_max": -0.30,
                "right_x_min": 0.30,
                "y_max": -0.15,
                "z_min": 0.50,
            },
            "all_original_measured_criteria_at_start": bool(row["acceptance_frame"]),
        }

        if not passed:
            failed = [name for name, value in checks.items() if not value]
            raise RuntimeError("Cannot begin free observation: " + ", ".join(failed))
        self.observe_enabled = True
        # This current physical sample can start the window; earlier good samples cannot.
        if row["acceptance_frame"]:
            self.stable_start_s = t

        return self.observation_start_state

    def _consume_contacts(self):
        contacts = self.expert.contacts
        for raw in contacts[self.contact_cursor :]:
            impulse = np.asarray(raw["impulse_Ns"], dtype=float)
            magnitude = float(np.linalg.norm(impulse))
            if not np.isfinite(magnitude) or magnitude <= 1e-9:
                continue
            a, b, t = str(raw["actor0"]), str(raw["actor1"]), float(raw["time_s"])
            pairs = [(a, b), (b, a)]
            relevant = False
            for hand in range(2):
                for x, y in pairs:
                    if any(_under(x, p) for p in self.hand_paths[hand]):
                        if any(_under(y, p) for p in self.paths.values()):
                            self.last_touch["apparatus", hand] = t
                            relevant = True
                        if _under(y, self.paths["Beam"]):
                            self.last_touch["support", hand] = t
                            relevant = True
                            phase = self.unbalanced_stage
                            if (
                                phase["free_reached_s"] is not None
                                and t >= phase["free_reached_s"]
                            ):
                                if hand == 0 and phase["left_contact_start_s"] is None:
                                    phase["left_contact_start_s"] = t
                                    phase["left_contact_record"] = {
                                        "time_s": t,
                                        "actor0": a,
                                        "actor1": b,
                                        "impulse_Ns": impulse.tolist(),
                                    }
                                    if self.rows:
                                        previous = self.rows[-1]
                                        phase["left_before_contact_state"] = {
                                            k: previous[k]
                                            for k in [
                                                "time_s",
                                                "beam_angle_deg",
                                                "beam_angular_speed_deg_s",
                                                "hand_clearance_m",
                                            ]
                                        }
                                elif hand == 1 and phase["relevel_complete_s"] is None:
                                    phase["right_beam_contact_during_relevel"] = True
                            intervals = self.support_intervals[hand]
                            until = t + self.CONTACT_MEMORY_S
                            if intervals and t <= intervals[-1][1] + 1e-12:
                                intervals[-1][1] = max(intervals[-1][1], until)
                            else:
                                intervals.append([t, until])
                        for load in range(2):
                            if _under(y, self.paths["Mass" + str(load)]):
                                self.last_touch["grasp", hand, load] = t
                                relevant = True
                                tr = self.transfers[load]
                                if hand == load and tr["start_s"] is None:
                                    tr["start_s"] = t
            for load, hanger in enumerate(["HangerLeft", "HangerRight"]):
                if any(
                    _under(x, self.paths["Mass" + str(load)])
                    and _under(y, self.paths[hanger])
                    for x, y in pairs
                ):
                    self.last_touch["hook", load] = t
                    relevant = True
                    if self.transfers[load]["lifted_s"] is not None:
                        self.transfers[load]["hook_contact_s"] = t
            if relevant:
                self.contact_rows.append(
                    {
                        "time_s": t,
                        "phase": str(raw.get("phase", "")),
                        "actor0": a,
                        "actor1": b,
                        "impulse_Ns": impulse.tolist(),
                        "impulse_magnitude_Ns": magnitude,
                    }
                )
        self.contact_cursor = len(contacts)

    def _recent(self, key, t, age=None):
        seen = self.last_touch.get(key, -math.inf)
        return -scene.DT <= t - seen <= (self.CONTACT_MEMORY_S if age is None else age)

    def _world_bound(self, path, value):
        p, _, _, _, r = value
        vertices = p + r.apply(self.bounds[path])
        return vertices.min(axis=0), vertices.max(axis=0)

    def _hook_geometry(self, load, states):
        name = "Mass" + str(load)
        hanger = ["HangerLeft", "HangerRight"][load]
        p, _, _, _, rotation = states[name]
        hp, _, _, _, hr = states[hanger]
        base = hr.inv().apply(p - hp) - self.eye_local
        endpoints, crossings, bore_crossings = [], [], []
        for a, b, radius in self.hook_segments[load]:
            a, b = [
                hr.inv().apply(p + rotation.apply(v) - hp) - self.eye_local
                for v in (a, b)
            ]
            endpoints.extend([a, b])
            if min(a[1], b[1]) <= 0 <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-10:
                q = a + (-a[1] / (b[1] - a[1])) * (b - a)
                radial = float(np.linalg.norm(q[[0, 2]]))
                # Combined authored contact skins are 0.25 mm; the wire remains in the bore.
                if radial + radius <= self.eye_radius + 0.00025:
                    crossing = {
                        "point_relative_eye_m": q.tolist(),
                        "centerline_radius_m": radial,
                        "wire_radius_m": radius,
                    }
                    bore_crossings.append(crossing)
                    if -0.00425 <= q[2] <= -0.001:
                        crossings.append(crossing)

        endpoints = np.array(endpoints)
        # The wire must extend beyond both faces of the actual 3 mm eye plate.
        spans = bool(endpoints[:, 1].min() < -0.002 and endpoints[:, 1].max() > 0.002)
        up = float(np.dot(rotation.apply([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]))
        z_ok = (
            -self.hook_heights[load] - 0.015
            <= base[2]
            <= -self.hook_heights[load] + 0.015
        )

        valid = bool(crossings and spans and z_ok and up >= math.cos(math.radians(35)))

        return {
            "through_eye": valid,
            "base_relative_eye_m": base.tolist(),
            "wire_intersects_eye": bool(bore_crossings and spans),
            "wire_bore_crossings": bore_crossings,
            "wire_crossings": crossings,
            "wire_spans_both_eye_faces": spans,
            "mass_axis_vertical_cosine": up,
        }

    def _natural_tilt_valid(self):
        phase = self.unbalanced_stage
        return bool(
            phase["free_reached_s"] is not None
            and self.NATURAL_TILT_MIN_DEG
            <= phase["maximum_natural_tilt_deg"]
            <= self.NATURAL_TILT_MAX_DEG
        )

    def _update_unbalanced_stage(
        self,
        t,
        angle,
        omega,
        hooks,
        hands_clear,
        no_contact,
        supporting,
        clearance,
        hand_states,
        states,
    ):
        phase = self.unbalanced_stage
        first_released = self.transfers[0]["released_s"] is not None
        second_unpicked = self.transfers[1]["start_s"] is None
        recent_hanger_contact = self._recent(("hook", 0), t)
        mass0_retained = bool(
            (hooks[0]["wire_intersects_eye"] or recent_hanger_contact)
            and states["Mass0"][0][2] - self.initial["Mass0"][2] >= self.LIFT_M
        )
        snapshot = {
            "time_s": t,
            "beam_angle_deg": angle,
            "beam_angular_speed_deg_s": omega,
            "hand_clearance_m": list(clearance),
            "no_recent_hand_contact": bool(no_contact),
            "actual_palm_positions_m": [h[0][0].tolist() for h in hand_states],
            "beam_support_contact_present": list(supporting),
            "mass0_through_eye": hooks[0]["through_eye"],
            "mass0_retained_during_motion": mass0_retained,
            "mass0_recent_hanger_contact": bool(recent_hanger_contact),
            "mass1_unpicked": second_unpicked,
        }
        free = bool(
            first_released
            and second_unpicked
            and phase["left_contact_start_s"] is None
            and all(hands_clear)
            and no_contact
        )
        if free:
            phase["last_free_sample_s"] = t
            if phase["free_start_s"] is None:
                phase["free_start_s"] = t
                phase["free_start_state"] = snapshot
            if abs(angle) > phase["maximum_natural_tilt_deg"]:
                phase["maximum_natural_tilt_deg"] = abs(angle)
                phase["maximum_natural_tilt_state"] = snapshot
            if (
                mass0_retained
                and -self.NATURAL_TILT_MAX_DEG <= angle <= -self.NATURAL_TILT_MIN_DEG
                and phase["free_reached_s"] is None
            ):
                phase["free_reached_s"] = t
                phase["free_reached_state"] = snapshot
        if phase["left_contact_start_s"] is not None:
            if phase["left_first_contact_state"] is None:
                phase["left_first_contact_state"] = snapshot
            end = (
                phase["relevel_complete_s"]
                if phase["relevel_complete_s"] is not None
                else t
            )
            ratio, gap, _, _, _ = _support_interval_stats(
                self.support_intervals[0], phase["left_contact_start_s"], end
            )
            phase["relevel_support_coverage"] = ratio
            phase["relevel_support_max_gap_s"] = gap
            if (
                phase["relevel_complete_s"] is None
                and self._natural_tilt_valid()
                and second_unpicked
                and mass0_retained
                and supporting[0]
                and not self._recent(("support", 1), t)
                and not phase["right_beam_contact_during_relevel"]
                and abs(angle) <= self.ANGLE_DEG
                and omega <= self.ANGULAR_SPEED_DEG_S
            ):
                phase["relevel_complete_s"] = t
                phase["relevel_complete_state"] = snapshot

    def _transfer_policy(self):
        coverage = []

        for i, tr in enumerate(self.transfers):
            end = (
                tr["released_s"]
                if tr["released_s"] is not None
                else self.last_step * scene.DT
            )
            ratio, gap, tail, covered, duration = _support_interval_stats(
                self.support_intervals[1 - i], tr["start_s"], end
            )
            tr.update(
                support_coverage=ratio,
                support_max_gap_s=gap,
                support_gap_s=tail,
                support_covered_time_s=covered,
                support_duration_s=duration,
            )
            coverage.append(
                ratio >= self.SUPPORT_COVERAGE and gap <= self.SUPPORT_MAX_GAP_S
            )

        a, b = self.transfers
        restored = self.unbalanced_stage["relevel_complete_s"]
        order = bool(
            a["released_s"] is not None
            and restored is not None
            and b["start_s"] is not None
            and a["released_s"] <= restored
            and b["start_s"] >= restored - scene.DT
        )
        return bool(
            all(coverage)
            and order
            and self.operator_exit_s is not None
            and self.support_exit_s is not None
        )

    def sample(self, expert=None, force=False):
        e = self.expert
        same_step = e.steps == self.last_step
        if e.steps < self.last_step or (same_step and not force):
            return self.rows[-1] if self.rows else None
        t = float(e.steps * scene.DT)
        self.last_step = e.steps
        self._consume_contacts()
        states = {n: _state(v) for n, v in self.views.items()}
        stand = _state(self.stand)
        pivot = stand[0] + stand[4].apply(self.anchor_local)
        bodies = {}
        for name, value in states.items():
            p, q, v, w, r = value
            ma = self.mass_api[name]
            mass = float(ma.GetMassAttr().Get())
            com = p + r.apply(np.asarray(ma.GetCenterOfMassAttr().Get(), dtype=float))
            force = mass * self.gravity
            torque = np.cross(com - pivot, force)
            bodies[name] = {
                "position_m": p.tolist(),
                "orientation_wxyz": q.tolist(),
                "linear_velocity_mps": v.tolist(),
                "angular_velocity_radps": w.tolist(),
                "actual_mass_kg": mass,
                "center_of_mass_world_m": com.tolist(),
                "gravity_force_N": force.tolist(),
                "gravity_moment_world_Nm": torque.tolist(),
                "gravity_moment_y_Nm": float(torque[1]),
                "signed_gravity_arm_m": float(
                    torque[1] / (mass * np.linalg.norm(self.gravity))
                ),
            }

        dynamic_bounds = {
            n: self._world_bound(self.paths[n], v) for n, v in states.items()
        }
        hand_states = [[_state(v) for v in hand] for hand in self.hand_views]
        hand_bounds = [
            [self._world_bound(p, v) for p, v in zip(paths, values)]
            for paths, values in zip(self.hand_paths, hand_states)
        ]
        clearance = [
            min(_distance(a, b) for a in hand for b in dynamic_bounds.values())
            for hand in hand_bounds
        ]
        hands_clear = [d >= self.HAND_CLEARANCE_M for d in clearance]
        hooks = [self._hook_geometry(i, states) for i in range(2)]

        if self.initial is None:
            self.initial = {n: states[n][0].tolist() for n in self.names}
            checks = []
            top = float(self.platform_bounds[1, 2])
            for i in range(2):
                name = "Mass" + str(i)
                actual = states[name][0]
                up = float(states[name][4].apply([0.0, 0.0, 1.0])[2])
                upright = math.degrees(math.acos(float(np.clip(up, -1.0, 1.0))))
                low, high = dynamic_bounds[name]
                positioned = bool(
                    np.linalg.norm(actual - np.asarray(scene.START[i], dtype=float))
                    < 0.005
                )
                footprint = bool(
                    np.all(low[:2] >= self.platform_bounds[0, :2] - 0.001)
                    and np.all(high[:2] <= self.platform_bounds[1, :2] + 0.001)
                )
                bottom = float(low[2])
                grounded = abs(bottom - top) <= 0.001
                valid = bool(
                    positioned
                    and footprint
                    and grounded
                    and upright <= self.INITIAL_UPRIGHT_DEG
                    and not hooks[i]["through_eye"]
                )
                checks.append(
                    {
                        "mass_index": i,
                        "actual_position_m": actual.tolist(),
                        "configured_start_m": list(scene.START[i]),
                        "upright_angle_deg": upright,
                        "bottom_world_z_m": bottom,
                        "support_top_world_z_m": top,
                        "position_matches_scene": positioned,
                        "within_base_footprint": footprint,
                        "base_supported": grounded,
                        "valid": valid,
                    }
                )
            self.initial_configuration = {
                "support_prim": self.platform_path,
                "actual_support_bounds_m": self.platform_bounds.tolist(),
                "loads": checks,
            }
            self.initial_ok = all(c["valid"] for c in checks)

        beam_distances = [
            min(_distance(a, dynamic_bounds["Beam"]) for a in hand)
            for hand in hand_bounds
        ]
        supporting = [
            self._recent(("support", i), t) and beam_distances[i] <= 0.003
            for i in range(2)
        ]

        for i, tr in enumerate(self.transfers):
            name = "Mass" + str(i)
            rise = float(states[name][0][2] - self.initial[name][2])
            tr["max_rise_m"] = max(tr["max_rise_m"], rise)
            own_distance = min(
                _distance(a, dynamic_bounds[name]) for a in hand_bounds[i]
            )
            if (
                tr["lifted_s"] is None
                and rise >= self.LIFT_M
                and own_distance <= 0.003
                and self._recent(("grasp", i, i), t)
            ):
                tr["lifted_s"] = t
            if tr["start_s"] is not None and tr["released_s"] is None and not same_step:
                # Geometry sample counts remain diagnostics; timing uses all contact events.
                tr["support_samples"] += 1
                tr["support_good_samples"] += int(supporting[1 - i])
            if tr["lifted_s"] is not None and hooks[i]["through_eye"]:
                if tr["hooked_s"] is None:
                    tr["hooked_s"] = t
                if (
                    tr["released_s"] is None
                    and tr["hook_contact_s"] is not None
                    and own_distance >= self.HAND_CLEARANCE_M
                    and not self._recent(("grasp", i, i), t, 0.10)
                ):
                    tr["released_s"] = t
        if (
            self.transfers[0]["released_s"] is not None
            and self.transfers[1]["start_s"] is None
            and all(supporting)
            and self.handoff_s is None
        ):
            self.handoff_s = t
        if self.transfers[1]["released_s"] is not None:
            if (
                self.operator_exit_s is None
                and hands_clear[1]
                and supporting[0]
                and not hands_clear[0]
            ):
                self.operator_exit_s = t
            if (
                self.operator_exit_s is not None
                and t > self.operator_exit_s
                and hands_clear[0]
                and self.support_exit_s is None
            ):
                self.support_exit_s = t

        direction = states["Beam"][4].apply([1.0, 0.0, 0.0])
        angle = math.degrees(math.atan2(-direction[2], direction[0]))
        omega_deg = math.degrees(float(np.linalg.norm(states["Beam"][3])))
        moments = [bodies["Mass" + str(i)]["gravity_moment_y_Nm"] for i in range(2)]
        relative = abs(sum(moments)) / max(
            (abs(moments[0]) + abs(moments[1])) / 2, 1e-12
        )
        net = sum(b["gravity_moment_y_Nm"] for b in bodies.values())
        speeds = [float(np.linalg.norm(states["Mass" + str(i)][2])) for i in range(2)]
        masses_correct = all(
            abs(bodies["Mass" + str(i)]["actual_mass_kg"] - m) < 1e-6
            for i, m in enumerate([0.050, 0.100])
        )
        off_table = all(
            states["Mass" + str(i)][0][2] - self.initial["Mass" + str(i)][2]
            >= self.LIFT_M
            for i in range(2)
        )
        no_hand_contact = all(not self._recent(("apparatus", h), t) for h in range(2))
        transfers_done = all(
            tr["lifted_s"] is not None
            and tr["released_s"] is not None
            and tr["hook_contact_s"] is not None
            for tr in self.transfers
        )

        self._update_unbalanced_stage(
            t,
            angle,
            omega_deg,
            hooks,
            hands_clear,
            no_hand_contact,
            supporting,
            clearance,
            hand_states,
            states,
        )

        criteria = {
            "initial_valid": self.initial_ok,
            "actual_load_masses": bool(masses_correct),
            "natural_contact_free_tilt": self._natural_tilt_valid(),
            "left_actual_contact_relevel": bool(
                self.unbalanced_stage["relevel_complete_s"] is not None
                and not self.unbalanced_stage["right_beam_contact_during_relevel"]
            ),
            "real_transfers": transfers_done,
            "sequential_support_policy": self._transfer_policy(),
            "hooks_retained": all(h["through_eye"] for h in hooks),
            "loads_off_table": bool(off_table),
            "both_hands_clear": all(hands_clear),
            "no_recent_hand_contact": no_hand_contact,
            "beam_angle": abs(angle) <= self.ANGLE_DEG,
            "beam_angular_speed": omega_deg <= self.ANGULAR_SPEED_DEG_S,
            "load_linear_speeds": max(speeds) <= self.LOAD_SPEED_M_S,
            "full_gravity_moment": abs(net) <= self.NET_MOMENT_NM,
            "load_moment_relation": relative <= self.LOAD_MOMENT_RELATIVE
            and moments[0] < 0 < moments[1],
        }

        finite = bool(
            all(
                np.isfinite(np.r_[value[0], value[1], value[2], value[3]]).all()
                for value in states.values()
            )
            and np.isfinite(net)
            and np.isfinite(relative)
        )
        criteria["finite_state"] = finite

        accepted = bool(all(criteria.values()))
        if self.observe_enabled and accepted:
            if self.stable_start_s is None:
                self.stable_start_s = t
            duration = t - self.stable_start_s
            self.max_stable_s = max(self.max_stable_s, duration)
            if duration >= self.OBSERVE_S - 1e-9 and self.success_time_s is None:
                self.success_time_s = t
        else:
            self.stable_start_s = None
            duration = 0.0

        row = {
            "time_s": t,
            "step": int(e.steps),
            "phase": str(e.current_phase),
            "pivot_world_m": pivot.tolist(),
            "bodies": bodies,
            "beam_angle_deg": angle,
            "beam_angular_speed_deg_s": omega_deg,
            "load_linear_speeds_mps": speeds,
            "net_full_gravity_moment_y_Nm": float(net),
            "load_gravity_moments_y_Nm": moments,
            "load_moment_relative_error": float(relative),
            "hook_geometry": hooks,
            "hand_clearance_m": clearance,
            "hand_body_positions_m": [[v[0].tolist() for v in h] for h in hand_states],
            "beam_support_contact_present": supporting,
            "criteria": criteria,
            "natural_tilt_max_deg": self.unbalanced_stage["maximum_natural_tilt_deg"],
            "left_relevel_completed": self.unbalanced_stage["relevel_complete_s"]
            is not None,
            "acceptance_frame": accepted,
            "observation_enabled": self.observe_enabled,
            "continuous_accepted_s": float(duration),
        }

        if same_step:
            self.rows[-1].update(row)
            return self.rows[-1]
        self.rows.append(row)
        return row

    def finish(self):
        self.sample()
        last = self.rows[-1]
        success = bool(
            self.observe_enabled
            and self.success_time_s is not None
            and last["acceptance_frame"]
            and last["continuous_accepted_s"] >= self.OBSERVE_S - 1e-9
        )

        failures = [k for k, v in last["criteria"].items() if not v]
        if not self.observe_enabled:
            failures.append("free_observation_not_started")
        if last["continuous_accepted_s"] < self.OBSERVE_S - 1e-9:
            failures.append("continuous_3s_observation")

        return {
            "success": success,
            "pass": success,
            "completion_time_s": self.success_time_s if success else None,
            "final_sim_time_s": last["time_s"],
            "physics_dt_s": scene.DT,
            "free_observation_enabled": self.observe_enabled,
            "free_observation_window_start": self.observation_start_state,
            "nominal_mass_inputs_g": [50.0, 100.0],
            "mass_measurement_basis": "actual authored MassAPI mass and COM transformed with current physics rigid-body poses",
            "gravity_world_mps2": self.gravity.tolist(),
            "state_sampling_hz": {
                "ordinary_action": 24,
                "natural_tilt_and_left_relevel": 240,
                "free_observation": 240,
            },
            "support_timing_basis": "Union of all actual positive-impulse hand-beam contact intervals, each extended by 0.05 s; clipped to grasp-to-release physical time, independent of state sampling cadence",
            "thresholds": {
                "beam_angle_deg": self.ANGLE_DEG,
                "beam_angular_speed_deg_s": self.ANGULAR_SPEED_DEG_S,
                "load_speed_mps": self.LOAD_SPEED_M_S,
                "net_moment_Nm": self.NET_MOMENT_NM,
                "load_moment_relative_error": self.LOAD_MOMENT_RELATIVE,
                "observation_s": self.OBSERVE_S,
                "minimum_lift_m": self.LIFT_M,
                "hand_geometry_clearance_m": self.HAND_CLEARANCE_M,
                "natural_tilt_min_deg": self.NATURAL_TILT_MIN_DEG,
                "natural_tilt_max_deg": self.NATURAL_TILT_MAX_DEG,
                "initial_upright_tolerance_deg": self.INITIAL_UPRIGHT_DEG,
                "support_contact_memory_s": self.CONTACT_MEMORY_S,
                "minimum_support_coverage": self.SUPPORT_COVERAGE,
                "maximum_support_gap_s": self.SUPPORT_MAX_GAP_S,
            },
            "initial_body_positions_m": self.initial,
            "initial_upright_base_configuration": self.initial_configuration,
            "unbalanced_free_tilt_and_left_relevel": self.unbalanced_stage,
            "transfers": self.transfers,
            "support_handoff_time_s": self.handoff_s,
            "operator_hand_exit_time_s": self.operator_exit_s,
            "support_hand_exit_time_s": self.support_exit_s,
            "maximum_continuous_accepted_s": self.max_stable_s,
            "failed_criteria": failures,
            "final_state": last,
            "samples": self.rows,
            "contacts": self.contact_rows,
        }


# Score measured PhysX state from a recorded joint-control stream.
from math import hypot, isfinite



STEP_IDS = (
    "lift_50g",
    "hang_50g_on_left",
    "observe_single_load_tilt",
    "restore_horizontal",
    "lift_100g",
    "hang_100g_on_right",
    "observe_free_balance",
)


class Measurements(Validator):
    LIFT_M = 0.020

    def _update_unbalanced_stage(self, *args):
        return None

    def _transfer_policy(self):
        return False

    def _consume_contacts(self):
        pending = self.expert.contacts[self.contact_cursor:]
        super()._consume_contacts()
        for contact in pending:
            impulse = contact["impulse_Ns"]
            magnitude = hypot(*impulse)
            if not isfinite(magnitude) or magnitude <= 1e-9:
                continue
            a, b = contact["actor0"], contact["actor1"]
            for load, hanger in enumerate(("HangerLeft", "HangerRight")):
                mass = self.paths[f"Mass{load}"]
                other = b if _under(a, mass) else a if _under(b, mass) else None
                if other is None or _under(other, mass):
                    continue
                if _under(other, self.paths[hanger]):
                    # The PhysX report impulse acts on actor0; reverse it for actor1.
                    upward_impulse = impulse[2] if _under(a, mass) else -impulse[2]
                    if upward_impulse > 1e-9:
                        self.last_touch["hanger_support", load] = contact["time_s"]
                else:
                    self.last_touch["other_load_contact", load] = contact["time_s"]


class PhysicalChecks:
    HANG_SECONDS = 0.10
    FREE_SECONDS = 2.0

    def __init__(self, stage, robot, *, beam_limit_deg, relative_error_tolerance):
        self.angle_tolerance_deg = beam_limit_deg * relative_error_tolerance
        self.data = Measurements(stage, robot)
        self.completed = {}
        self.free_since = {}
        self.minimum_free_angle = {}

    def _rise(self, row, load):
        name = f"Mass{load}"
        return row["bodies"][name]["position_m"][2] - self.data.initial[name][2]

    def _lifted(self, row, load):
        rise = self._rise(row, load)
        if rise >= self.data.LIFT_M and self._held(load, row["time_s"]):
            return {"rise_m": rise}
        return None

    def _held(self, load, t):
        return any(self.data._recent(("grasp", hand, load), t) for hand in range(2))

    def _supported_by_hanger(self, row, load):
        data, t = self.data, row["time_s"]
        return (row["hook_geometry"][load]["through_eye"] and self._rise(row, load) >= data.LIFT_M
                and not self._held(load, t) and not data._recent(("other_load_contact", load), t)
                and data._recent(("hanger_support", load), t))

    def _observe_free(self, index, valid, time_s, angle):
        if not valid:
            self.free_since.pop(index, None)
            self.minimum_free_angle.pop(index, None)
            return 0.0
        since = self.free_since.setdefault(index, time_s)
        self.minimum_free_angle[index] = min(angle, self.minimum_free_angle.get(index, angle))
        return time_s - since

    def observe(self):
        data = self.data
        row = data.sample()
        data.rows[:] = [row]
        data.expert.contacts.clear()
        data.contact_cursor = 0
        data.contact_rows.clear()
        if not data.initial_ok:
            return
        for index in range(len(STEP_IDS)):
            if index not in self.completed:
                self._observe_check(index, row)

    def _observe_check(self, i, row):
        data = self.data
        t = row["time_s"]
        angle = row["beam_angle_deg"]
        criteria = row["criteria"]
        hook_geometry = row["hook_geometry"]
        hooked = [hook["through_eye"] for hook in hook_geometry]
        event = None

        if i in (0, 4):
            event = self._lifted(row, 0 if i == 0 else 1)

        elif i in (1, 5):
            load = 0 if i == 1 else 1
            supported = self._supported_by_hanger(row, load)
            if load == 1:
                supported = supported and self._supported_by_hanger(row, 0)
            duration = self._observe_free(i, supported, t, angle)
            if duration >= self.HANG_SECONDS - 1e-9:
                event = {"hanger_contact_s": data.last_touch["hanger_support", load],
                         "rise_m": self._rise(row, load), "continuous_s": duration}

        elif i == 2:
            second_load_rise = self._rise(row, 1)
            first_retained = hooked[0] or hook_geometry[0]["wire_intersects_eye"]
            free = (first_retained and self._rise(row, 0) >= data.LIFT_M
                    and not data._recent(("other_load_contact", 0), t)
                    and not hooked[1] and second_load_rise < data.LIFT_M
                    and criteria["no_recent_hand_contact"])
            duration = self._observe_free(i, free, t, angle)
            if duration >= self.FREE_SECONDS - 1e-9:
                event = {"continuous_s": duration, "minimum_beam_angle_deg": self.minimum_free_angle[i]}

        elif i == 3:
            if (hooked[0] and not hooked[1] and self._rise(row, 1) < data.LIFT_M
                    and any(row["beam_support_contact_present"])
                    and abs(angle) <= self.angle_tolerance_deg and criteria["beam_angular_speed"]):
                event = {"beam_angle_deg": angle, "angle_tolerance_deg": self.angle_tolerance_deg,
                         "angular_speed_deg_s": row["beam_angular_speed_deg_s"]}

        elif i == 6:
            free = (all(hooked) and criteria["loads_off_table"] and criteria["no_recent_hand_contact"]
                    and all(not data._recent(("other_load_contact", load), t) for load in range(2)))
            duration = self._observe_free(i, free, t, angle)
            if duration >= data.OBSERVE_S - 1e-9:
                event = {"continuous_s": duration, "beam_angle_deg": angle,
                         "angular_speed_deg_s": row["beam_angular_speed_deg_s"],
                         "load_moments_Nm": row["load_gravity_moments_y_Nm"]}

        if event is not None:
            self.completed[i] = {"time_s": t, **event}
            self.free_since.pop(i, None)
            self.minimum_free_angle.pop(i, None)

    def result(self):
        count = len(self.completed)
        return {
            "success": count == len(STEP_IDS),
            "limits": {"relevel_angle_deg": self.angle_tolerance_deg,
                       "hanger_support_seconds": self.HANG_SECONDS,
                       "single_load_free_seconds": self.FREE_SECONDS, "balance_seconds": self.data.OBSERVE_S},
            "scoring_checks": {
                step: {
                    "passed": index in self.completed,
                    "evidence": (
                        {"status": "passed", **self.completed[index]} if index in self.completed
                        else {"status": "failed"}
                    ),
                }
                for index, step in enumerate(STEP_IDS)
            },
        }
