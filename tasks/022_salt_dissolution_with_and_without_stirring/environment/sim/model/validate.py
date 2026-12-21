"""Independent verdict from measured rigid-body, material and contact states."""
from collections import deque
import math
import numpy as np
import omni.physx
from pxr import PhysicsSchemaTools
from scipy.spatial.transform import Rotation


def _under(path, root):
    return path == root or path.startswith(root + "/")


def _array(value):
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


class Validator:
    def __init__(self, runtime):
        self.r = runtime
        self.a = runtime.meta["configuration"]["task"]["acceptance"]
        self.x = runtime.meta["configuration"]["task"]["experiment"]
        self.criteria = [False] * 5
        self.times = [None] * 5
        self.failures = []
        self.samples = []
        self.contacts = {}
        self.grasps = {}
        self.circle = deque()
        self.circle_evidence = None
        self.circle_best_evidence = None
        self.pours = {"stirred": [], "still": []}
        self.completion = None
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def _contact(self, headers, data):
        now = self.r.steps / 240.0
        for h in headers:
            if not h.num_contact_data:
                continue
            paths = [str(PhysicsSchemaTools.intToSdfPath(getattr(h, k))) for k in ("actor0", "actor1")]
            impulse = sum(float(np.linalg.norm(data[j].impulse))
                          for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
            if impulse > 1e-10:
                self.contacts[tuple(paths)] = now
            if impulse <= 1e-6:
                continue
            robot_paths = [p for p in paths if _under(p, self.r.meta["robot"]["root"])]
            if not robot_paths:
                continue
            # Intentional grasp contact is limited to physical finger links.
            allowed = False
            for side, arm in self.r.meta["robot"]["arms"].items():
                for finger in ("left_finger", "right_finger"):
                    if any(_under(p, arm[finger]) for p in robot_paths):
                        other = paths[1] if _under(paths[0], arm[finger]) else paths[0]
                        allowed |= any(_under(other, self.r.meta["objects"][name]["root"])
                                       for name in ("stirred_dose", "still_dose", "rod"))
            if not allowed:
                issue = "unexpected_robot_contact: " + " / ".join(paths)
                if issue not in self.failures:
                    self.failures.append(issue)

    def bilateral(self, name, side, recent=0.10):
        root = self.r.meta["objects"][name]["root"]
        arm = self.r.meta["robot"]["arms"][side]
        now = self.r.steps / 240.0
        return all(any(t >= now-recent and
                       ((_under(a, root) and _under(b, arm[f])) or
                        (_under(b, root) and _under(a, arm[f])))
                       for (a, b), t in self.contacts.items())
                   for f in ("left_finger", "right_finger"))

    def _home(self, name, state):
        actual = state["objects"][name]
        home = self.r.meta["objects"][name]
        delta = np.linalg.norm(np.asarray(actual["position_m"]) - home["home_position_m"])
        q = Rotation.from_quat(np.roll(actual["quaternion_wxyz"], -1))
        q0 = Rotation.from_quat(np.roll(home["home_quaternion_wxyz"], -1))
        if name == "rod":
            # A round, unmarked rod may roll or exchange its identical ends.
            angle = math.acos(np.clip(abs(np.dot(q.apply([1, 0, 0]), q0.apply([1, 0, 0]))), 0.0, 1.0))
        else:
            angle = (q * q0.inv()).magnitude()
        return (delta <= self.a["home_position_tolerance_m"] and
                angle <= math.radians(self.a["home_angle_tolerance_deg"]) and
                np.linalg.norm(actual["linear_velocity_mps"]) <= self.a["released_speed_max_mps"])

    def _released(self, name):
        if name not in self.grasps:
            return False
        now = self.r.steps / 240.0
        root = self.r.meta["objects"][name]["root"]
        for (a, b), t in self.contacts.items():
            if t < now-0.06:
                continue
            if ((_under(a, root) and _under(b, self.r.meta["robot"]["root"])) or
                (_under(b, root) and _under(a, self.r.meta["robot"]["root"]))):
                return False
        ids = self.r.meta["robot"]["indices"][self.grasps[name]]["fingers"]
        return bool(np.min(_array(self.r.system.get_dof_positions())[0, ids]) > 0.025)

    def _mark(self, index, now):
        if not self.criteria[index]:
            self.criteria[index] = True
            self.times[index] = now

    def sample(self):
        state = self.r.read_state()
        now = self.r.steps / 240.0
        if abs(state["material"]["mass_error_g"]) > 1e-6 and "salt_mass_not_conserved" not in self.failures:
            self.failures.append("salt_mass_not_conserved")
        for name in ("stirred_dose", "still_dose", "rod"):
            for side in ("left", "right"):
                if self.bilateral(name, side):
                    self.grasps[name] = side
        for group in ("stirred", "still"):
            dose = state["doses"][group]
            if dose["above_target"] and dose["pour_angle_deg"] >= 95.0:
                offset = np.asarray(dose["lowest_rim_world_m"])[:2] - np.asarray(state["objects"][group+"_beaker"]["position_m"])[:2]
                self.pours[group].append([dose["pour_angle_deg"], dose["clearance_m"], *offset])
        delivered = state["beakers"]["stirred"]["received_g"] >= self.a["dose_delivered_min_g"]
        if delivered and self.pours["stirred"] and self._home("stirred_dose", state) and self._released("stirred_dose"):
            self._mark(0, now)
        tip = np.asarray(state["rod"]["tip_m"])
        center = np.asarray(state["objects"]["stirred_beaker"]["position_m"])
        radius = float(np.linalg.norm(tip[:2]-center[:2]))
        level = state["beakers"]["stirred"]["water_level_m"]
        bottom = center[2] + 0.004
        immersed = (tip[2] <= level-self.a["immersion_min_m"] and
                    tip[2] >= bottom+0.001 and radius <= 0.030)
        held = any(self.bilateral("rod", side) for side in ("left", "right"))
        if self.criteria[0] and immersed and held:
            self._mark(1, now)
        if immersed and not self.criteria[0] and "rod_entered_before_first_cup_return" not in self.failures:
            self.failures.append("rod_entered_before_first_cup_return")
        self._circle(now, tip, center, radius, immersed and held)
        if self.criteria[2] and self._home("rod", state) and self._released("rod"):
            self._mark(3, now)
        still = state["beakers"]["still"]["received_g"]
        if still > 0.05 and not self.criteria[3] and "second_dose_before_rod_return" not in self.failures:
            self.failures.append("second_dose_before_rod_return")
        if self.criteria[3] and still >= self.a["dose_delivered_min_g"] and self._home("still_dose", state) and self._released("still_dose"):
            if self._matched_pours():
                self._mark(4, now)
        for name in ("stirred_beaker", "still_beaker"):
            if not self._home(name, state) and "receiving_beaker_displaced" not in self.failures:
                self.failures.append("receiving_beaker_displaced")
        if all(self.criteria) and not self.failures and self.completion is None:
            self.completion = now
        row = {"time_s": now, "criteria": list(self.criteria), "rod_radius_m": radius,
               "rod_immersed": immersed, "state": state}
        return row

    def _circle(self, now, tip, center, radius, immersed_held):
        valid = (self.criteria[1] and immersed_held and
                 abs(radius-self.x["stir_radius_m"]) <= self.a["stir_radius_tolerance_m"])
        if not valid:
            self.circle.clear()
            return
        angle = math.atan2(tip[1]-center[1], tip[0]-center[0])
        delta = 0.0 if not self.circle else math.atan2(math.sin(angle-self.circle[-1][1]), math.cos(angle-self.circle[-1][1]))
        cumulative = delta + (self.circle[-1][2] if self.circle else 0.0)
        self.circle.append((now, angle, cumulative, radius, abs(delta)))
        duration = self.x["stir_duration_s"]
        tolerance = self.a["stir_duration_tolerance_s"]
        while self.circle and now-self.circle[0][0] > duration+tolerance:
            self.circle.popleft()
        elapsed = now-self.circle[0][0]
        if elapsed < duration-tolerance:
            return
        net = abs(cumulative-self.circle[0][2])
        turns = net / (2*math.pi)
        travel = sum(row[4] for row in list(self.circle)[1:])
        active_fraction = sum(row[4] > 1e-5 for row in list(self.circle)[1:]) / max(1, len(self.circle)-1)
        if (abs(turns-self.x["stir_turns"]) <= self.a["stir_turns_tolerance"] and
                travel <= net/0.98 and active_fraction >= 0.90):
            evidence = {"start_s": self.circle[0][0], "end_s": now,
                                    "duration_s": elapsed, "turns": turns,
                                    "active_fraction": active_fraction,
                                    "radius_min_m": min(row[3] for row in self.circle),
                                    "radius_max_m": max(row[3] for row in self.circle),
                                    "continuous_submersion_and_grasp": True}
            if self.circle_evidence is None:
                self.circle_evidence = evidence
            def measurement_error(value):
                return (abs(value["turns"]-self.x["stir_turns"])/self.a["stir_turns_tolerance"] +
                        abs(value["duration_s"]-duration)/tolerance)
            if self.circle_best_evidence is None or measurement_error(evidence) < measurement_error(self.circle_best_evidence):
                self.circle_best_evidence = evidence
            self._mark(2, now)

    def _matched_pours(self):
        if not all(self.pours.values()):
            return False
        peak = [max(row[0] for row in self.pours[group]) for group in ("stirred", "still")]
        vectors = []
        for group, angle in zip(("stirred", "still"), peak):
            rows = [row[1:] for row in self.pours[group] if row[0] >= angle-3.0]
            vectors.append(np.median(rows, axis=0))
        return (abs(peak[0]-peak[1]) <= self.a["matched_pour_angle_tolerance_deg"] and
                abs(vectors[0][0]-vectors[1][0]) <= self.a["matched_pour_clearance_tolerance_m"] and
                np.linalg.norm(vectors[0][1:]-vectors[1][1:]) <= self.a["matched_pour_clearance_tolerance_m"])

    def finish(self):
        self.sample()
        self.subscription = None
        names = ["stirred_dose_and_return", "rod_immersed", "ten_turns_five_seconds",
                 "rod_returned_and_released", "still_dose_and_return"]
        failed = [name for name, ok in zip(names, self.criteria) if not ok] + self.failures
        return {"success": not failed, "criteria": dict(zip(names, self.criteria)),
                "criterion_times_s": dict(zip(names, self.times)),
                "completion_time_s": self.completion,
                "final_sim_time_s": self.r.steps/240.0,
                "failed_criteria": failed, "stir_measurement": self.circle_evidence,
                "stir_best_measured_window": self.circle_best_evidence,
                "material_state": self.r.read_state(),
                "contact_pair_count": len(self.contacts), "samples": self.samples}
