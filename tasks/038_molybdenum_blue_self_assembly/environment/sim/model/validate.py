"""Score five physical milestones from the trusted workcell state."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .operations import Contacts


def _rot(q_wxyz):
    return Rotation.from_quat(np.roll(np.asarray(q_wxyz, dtype=float), -1))


def _finite(obj):
    if isinstance(obj, dict):
        return all(_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_finite(v) for v in obj)
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    return True


class Evidence:
    CRITERIA = (
        "dissolve_and_return_stirring_rod",
        "pour_zinc_granules_and_return_cup",
        "pour_molybdate_solution_and_return_beaker",
        "dropwise_hcl_addition_and_return_pipette",
        "retract_arms_and_observe_mo154_reaction",
    )
    OBJECTS = ("StirringRod", "ZincCup", "MolybdateBeaker", "HClDropperBottle")
    FIELDS = (
        "dissolved_fraction", "zinc_in_tube", "zinc_in_cup", "spilled_zinc_count",
        "tube_liquid_ml", "molybdate_beaker_ml", "spilled_ml", "hcl_aspirated",
        "drops_discharged", "drops_landed", "reaction_time_s", "zinc_corrosion_fraction",
    )
    ROD_SETTLE_S = 0.30
    WATCH_S = 15.0

    def __init__(self, runtime):
        self.r = runtime
        self.meta = runtime.meta
        self.contacts = Contacts(runtime)
        self.passed = {}
        self.issues = {}
        self.last_state = None
        self.rod_held = False
        self.rod_seated_since = None
        self.solution_before_acid_ml = 0.0
        self.watch_since = None
        self.longest_watch_s = 0.0

    def _home_error(self, name, state):
        info = self.meta["objects"][name]
        cur = state["objects"][name]
        offset = np.linalg.norm(np.asarray(cur["position_m"]) - info["home_position_m"])
        axis = [1, 0, 0] if name == "StirringRod" else [0, 0, 1]
        up_now = _rot(cur["quaternion_wxyz"]).apply(axis)
        up_home = _rot(info["home_quaternion_wxyz"]).apply(axis)
        tilt = math.degrees(math.acos(np.clip(np.dot(up_now, up_home), -1, 1)))
        return float(offset), tilt

    def _at_home(self, name, state, pos_tol, tilt_tol_deg):
        offset, tilt = self._home_error(name, state)
        return offset <= pos_tol and tilt <= tilt_tol_deg

    def _rod_seat(self, state):
        name = "StirringRod"
        obj, info = state["objects"][name], self.meta["objects"][name]
        rest = self.meta["objects"]["StirringRodRest"]["home_position_m"]
        axis = _rot(obj["quaternion_wxyz"]).apply([1, 0, 0])
        tip = np.asarray(obj["position_m"]) - rest + axis * info["tip_local_m"][0]
        # Locate the rod axis at the top of the sleeve, independently of its centre pose.
        bore = tip + axis * ((0.034 - tip[2]) / max(0.1, axis[2]))
        return float(np.linalg.norm(bore[:2])), float(tip[2])

    def _reading(self, index, state):
        proc = state["process"]
        reading = {"time_s": state["time_s"], **{key: proc[key] for key in self.FIELDS}}
        if index < len(self.OBJECTS):
            offset, tilt = self._home_error(self.OBJECTS[index], state)
            reading.update(home_offset_m=offset, home_tilt_deg=tilt)
        if index == 0:
            radius, tip_height = self._rod_seat(state)
            reading.update(rod_sleeve_radius_m=radius, rod_tip_height_m=tip_height,
                           rod_speed_m_s=math.hypot(*state["objects"]["StirringRod"]["linear_velocity_mps"]))
        if index == 2:
            reading.update(solution_in_tube_before_acid_ml=self.solution_before_acid_ml,
                           solution_spilled_ml=proc["solution_spilled_ml"])
        if index == 4:
            reading["uninterrupted_watch_s"] = self.longest_watch_s
        return reading

    def _fail(self, index, reason):
        self.issues.setdefault(index, set()).add(reason)

    def _mark(self, index, state):
        if index not in self.passed:
            self.passed[index] = self._reading(index, state)

    def sample(self):
        state = self.r.read_state()
        if self.last_state is not None:
            if state["physics_steps"] == self.last_state["physics_steps"]:
                return
            if state["physics_steps"] < self.last_state["physics_steps"]:
                raise RuntimeError("Simulation time reversed")
        if not _finite(state):
            raise RuntimeError("Non-finite workcell state")
        self.last_state = state
        now, proc = state["time_s"], state["process"]
        held = {name: any(self.contacts.bilateral(name, side) for side in ("left", "right"))
                for name in self.OBJECTS}
        self.rod_held |= held["StirringRod"]

        if 0 not in self.passed:
            radius, tip_height = self._rod_seat(state)
            seated = (
                proc["dissolved_fraction"] >= 0.99 and self.rod_held and not held["StirringRod"]
                and radius <= 0.004 and 0.005 <= tip_height <= 0.017
                and math.hypot(*state["objects"]["StirringRod"]["linear_velocity_mps"]) <= 0.010
                and self._at_home("StirringRod", state, 0.022, 13.0)
            )
            if not seated:
                self.rod_seated_since = None
            elif self.rod_seated_since is None:
                self.rod_seated_since = now
            elif now - self.rod_seated_since + 1e-9 >= self.ROD_SETTLE_S:
                self._mark(0, state)

        pellet_count = int(self.meta["experiment"]["zinc_pellet_count"])
        if proc["zinc_total_accounted"] != pellet_count:
            self._fail(1, "zinc_count_not_conserved")
        if proc["spilled_zinc_count"] > 3:
            self._fail(1, "zinc_spilled_beyond_tolerance")
        if (proc["zinc_in_tube"] >= pellet_count - 3 and proc["zinc_in_cup"] == 0
                and not held["ZincCup"] and self._at_home("ZincCup", state, 0.014, 6.0)):
            self._mark(1, state)

        if proc["drops_discharged"] == 0:
            if proc["dissolved_fraction"] >= 0.99:
                self.solution_before_acid_ml = proc["tube_liquid_ml"]
            if abs(proc["volume_error_ml"]) > 1e-5:
                self._fail(2, "liquid_volume_not_conserved")
        if proc["solution_spilled_ml"] > 0.0:
            self._fail(2, "solution_spilled")
        if (self.solution_before_acid_ml >= 14.3 and proc["molybdate_beaker_ml"] <= 0.5
                and not held["MolybdateBeaker"] and self._at_home("MolybdateBeaker", state, 0.014, 6.0)):
            self._mark(2, state)

        tube = state["objects"]["ReactionTube"]
        tube_pos = np.asarray(tube["position_m"])
        mouth = tube_pos + _rot(tube["quaternion_wxyz"]).apply(self.meta["objects"]["ReactionTube"]["opening_local_m"])
        if held["HClDropperBottle"] and proc["tube_liquid_ml"] > 0:
            dropper = state["objects"]["HClDropperBottle"]
            tip = np.asarray(dropper["position_m"]) + _rot(dropper["quaternion_wxyz"]).apply(
                self.meta["objects"]["HClDropperBottle"]["tip_local_m"])
            liquid_z = tube_pos[2] + proc["tube_liquid_surface_local_m"]
            if np.linalg.norm(tip[:2] - mouth[:2]) <= 0.015 and tip[2] <= liquid_z + 0.0005:
                self._fail(3, "hcl_dropper_tip_touched_reaction_liquid")
        if proc["drops_landed"] > 5:
            self._fail(3, "too_many_acid_drops")
        if proc["drops_landed"] and (self.solution_before_acid_ml <= 0 or proc["zinc_in_tube"] == 0):
            self._fail(3, "acid_landed_before_tube_prepared")
        if (proc["hcl_aspirated"] and proc["drops_landed"] == 5
                and not held["HClDropperBottle"] and self._at_home("HClDropperBottle", state, 0.010, 6.0)):
            self._mark(3, state)

        watching = (
            proc["reaction_time_s"] > 0.02 and not any(held.values())
            and all(np.linalg.norm(np.asarray(hand["position_m"]) - mouth) >= 0.22
                    for hand in state["hands"].values())
        )
        if not watching:
            self.watch_since = None
        elif self.watch_since is None:
            self.watch_since = now
        else:
            self.longest_watch_s = max(self.longest_watch_s, now - self.watch_since)
            if self.longest_watch_s + 1e-9 >= self.WATCH_S:
                self._mark(4, state)

    def result(self):
        checks = {}
        for index, name in enumerate(self.CRITERIA):
            issues = self.issues.get(index, ())
            passed = index in self.passed and not issues
            reading = self.passed[index] if passed else self._reading(index, self.last_state)
            evidence = {"status": "passed" if passed else "failed", **reading}
            if issues:
                evidence["observed_issues"] = sorted(issues)
            checks[name] = {"passed": passed, "evidence": evidence}
        return {"scoring_policy": "independent_progress",
                "success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}

