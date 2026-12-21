"""Score measured chemical operations and instrument handling independently."""
import math

import numpy as np

from .paths import FORMALIN, LUMINOL_VIAL, PEROXIDE, PREP, REACTOR, WATER
from .robot import PALMS, ROBOT


class Checks:
    IDS = ("add_luminol_and_return_vial", "pour_water_and_return_cylinder",
           "magnetic_stir_to_dissolution", "pour_formalin_and_return_cylinder",
           "transfer_solution_to_reactor", "pour_peroxide_and_return_cylinder",
           "observe_two_color_chemiluminescence")
    RETURN_HOLD_S = .10
    EARLY_LIQUID_ML = .10
    TRANSFERS = {
        1: ("water", WATER, "water_transferred_ml_min"),
        3: ("formalin", FORMALIN, "formalin_transferred_ml_min"),
        4: ("prep", PREP, "prep_transferred_ml_min"),
        5: ("peroxide", PEROXIDE, "peroxide_transferred_ml_min"),
    }

    def __init__(self, cfg, homes, hz):
        self.hz = hz
        self.acc = cfg["acceptance"]
        self.observe_s = cfg["process"]["reaction_observe_s"]
        self.homes = {path: np.asarray(pos) for path, pos in homes.items()}
        self.max_red = self.max_dual = self.max_blue = self.max_foam = self.clear_s = 0.
        self.saw_red_phase = False
        self.started = set()
        self.early = set()
        self.completed = {}
        self.latest = {}
        self.dwell = dict.fromkeys(self.IDS, 0)
        self.stir_completed = False
        self.reaction_prepared = False

    def returned(self, path, poses, contacts):
        pos, rotation = poses[path]
        error = float(np.linalg.norm(pos - self.homes[path]))
        tilt = math.degrees(math.acos(float(np.clip(rotation[2, 2], -1., 1.))))
        force = contacts.force(path, ROBOT + "/")
        evidence = dict(vessel=path.rsplit("/", 1)[1], home_error_m=error,
                        tilt_deg=tilt, robot_contact_n=float(force))
        return (error <= self.acc["home_pos_tol_m"]
                and tilt <= self.acc["home_tilt_tol_deg"] and force < .025), evidence

    def _sample(self, index, valid, hold, tick, evidence):
        key = self.IDS[index]
        self.dwell[key] = self.dwell[key] + 1 if valid else 0
        self.latest[key] = dict(sim_time_s=tick / self.hz, stable_s=self.dwell[key] / self.hz, **evidence)
        if self.dwell[key] >= max(1, math.ceil(hold * self.hz)):
            self.completed.setdefault(key, self.latest[key])

    def sample(self, proc, state, poses, contacts, tick):
        acc, received = self.acc, proc.received_ml
        luminol_ready = proc.luminol_added_frac >= acc["luminol_added_min_frac"]
        water_ready = luminol_ready and received["water"] >= acc["water_transferred_ml_min"]
        dissolved = proc.dissolved_fraction >= acc["dissolution_min_frac"]
        # The first physical completion belongs to this batch, regardless of tool parking.
        if dissolved and 2 not in self.started:
            self.started.add(2)
            if not water_ready:
                self.early.add(2)
        self.stir_completed |= water_ready and dissolved and not proc.stir_on and proc.stir_toggles >= 2
        mixture_ready = self.stir_completed and received["formalin"] >= acc["formalin_transferred_ml_min"]
        reactor_loaded = mixture_ready and received["prep"] >= acc["prep_transferred_ml_min"]
        ready = {1: luminol_ready, 3: self.stir_completed, 4: mixture_ready, 5: reactor_loaded}
        for i, (liquid, _, _) in self.TRANSFERS.items():
            if i not in self.started and received[liquid] > self.EARLY_LIQUID_ML:
                self.started.add(i)
                if not ready[i]:
                    self.early.add(i)
        if proc.reaction_started and 6 not in self.started:
            self.started.add(6)
            self.reaction_prepared = reactor_loaded and 4 not in self.early and 5 not in self.early

        returned, evidence = self.returned(LUMINOL_VIAL, poses, contacts)
        self._sample(0, returned and luminol_ready, self.RETURN_HOLD_S, tick,
                     dict(evidence, received_fraction=proc.luminol_added_frac))
        self._sample(2, self.stir_completed, 0, tick, dict(
            dissolved_fraction=proc.dissolved_fraction, stirrer_on=proc.stir_on,
            stirrer_toggles=proc.stir_toggles, water_ready=water_ready))
        for i, (liquid, vessel, threshold) in self.TRANSFERS.items():
            returned, evidence = self.returned(vessel, poses, contacts)
            amount, spill = received[liquid], proc.spilled_by_transfer_ml[liquid]
            valid = returned and amount >= acc[threshold] and spill <= acc["max_spilled_ml"]
            evidence.update(received_ml=amount, spilled_ml=spill)
            if i == 4:
                valid = valid and proc.prep_ml <= 2.0
                evidence["remaining_ml"] = proc.prep_ml
            self._sample(i, valid, self.RETURN_HOLD_S, tick, evidence)

        red = float(state["red_intensity"])
        blue = float(state["blue_intensity"])
        self.max_red = max(self.max_red, red)
        if self.max_dual >= acc["dual_switch_min"] and blue > red:
            self.max_blue = max(self.max_blue, blue)
        if self.saw_red_phase:
            self.max_dual = max(self.max_dual, 1.4 * min(red, blue))
        self.saw_red_phase |= red >= acc["red_peak_min"] and blue < red * .25
        self.max_foam = max(self.max_foam, float(state["foam_height_m"]))
        center = poses[REACTOR][0]
        clearance = min(float(np.linalg.norm(poses[path][0] - center)) for path in PALMS.values())
        self.clear_s = self.clear_s + 1/self.hz if proc.reaction_started and clearance >= acc["observe_clearance_min_m"] else 0.
        valid = (proc.reaction_started and self.reaction_prepared and self.saw_red_phase
                 and self.max_blue >= .65 and self.max_foam >= acc["blue_foam_peak_height_min_m"]
                 and self.clear_s >= 14. and proc.t_react >= self.observe_s)
        self._sample(6, valid, 0, tick, dict(
            red_peak=self.max_red, red_phase_seen=self.saw_red_phase, simultaneous_color_peak=self.max_dual,
            later_blue_peak=self.max_blue, foam_peak_m=self.max_foam, reaction_duration_s=proc.t_react,
            continuous_clear_s=self.clear_s, hand_clearance_m=clearance, reaction_prepared=self.reaction_prepared))

    def result(self):
        checks = {}
        for i, key in enumerate(self.IDS):
            latest = self.latest[key]
            issues = []
            if i in self.early:
                issues.append("physical_prerequisite_missing_at_start")
            if i in self.TRANSFERS and latest["spilled_ml"] > self.acc["max_spilled_ml"]:
                issues.append("transfer_spill_beyond_tolerance")
            passed = key in self.completed and not issues
            evidence = dict(self.completed[key] if passed else latest, status="passed" if passed else "failed")
            if issues:
                evidence["observed_issues"] = issues
            checks[key] = {"passed": passed, "evidence": evidence}
        return {"scoring_policy": "independent_progress", "success": all(x["passed"] for x in checks.values()),
                "scoring_checks": checks}

