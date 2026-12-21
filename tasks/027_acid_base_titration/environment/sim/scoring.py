"""Observe physical progress without accepting the caller's phase or actions as evidence."""

from copy import deepcopy
import math

import numpy as np

CRITERIA = (
    "position_pipette_over_acid",
    "aspirate_acid_aliquot",
    "position_pipette_over_flask",
    "dispense_aliquot_into_flask",
    "position_flask_under_burette",
    "mix_and_reach_endpoint",
)


class Checks:
    def __init__(self, active, tolerance, aliquot_tolerance_ml):
        self.process = active["process"]
        self.target_ml = self.process.parameters["aliquot_ml"]
        self.tolerance = tolerance
        self.aliquot_tolerance_ml = aliquot_tolerance_ml
        self.initial_reading = None
        self.initial_burette = self.process.states["Burette"].volume_ml
        self.passed = {}
        self.latest_by_criterion = {}
        self.aspirated_ml = self.dispensed_ml = self.titrant_ml = 0.
        self.hold_from = None
        self.mixing_min = self.mixing_max = None
        self.reversal_m = 0.
        self.was_aspiration_armed = False
        self.prepressed_in_air = False
        self.return_stayed_in_acid = False
        self.completed_draw_in_acid = False
        self.draw_had_target_volume = False

    def near_aliquot(self, value):
        return abs(value - self.target_ml) <= self.aliquot_tolerance_ml

    def acid_surface_clearance(self):
        p = self.process
        tip, _ = p._native_pose("PipettorTip")
        local_tip = np.r_[tip, 1.] @ np.linalg.inv(p.matrix("AcidBottle"))
        return p.surface_clearance("AcidBottle", local_tip)

    def track_aspiration(self, aligned):
        p = self.process
        armed = p.pipette_meter.aspiration_armed
        # The meter resets at the end of the return stroke. Preserve the source
        # observed on that very tick before a later withdrawal changes the pose.
        if armed and not self.was_aspiration_armed:
            self.prepressed_in_air = aligned and self.acid_surface_clearance() > 0.
            self.return_stayed_in_acid = True
            self.completed_draw_in_acid = False
            self.draw_had_target_volume = False
        if p.pipette_meter.phase == "aspirating" and p.aspiration_source != "AcidBottle":
            self.return_stayed_in_acid = False
        if self.was_aspiration_armed and not armed:
            self.completed_draw_in_acid = (
                self.return_stayed_in_acid and p.aspiration_source == "AcidBottle"
                and p.pipette_meter.at_rest(p.pipette_plunger_m))
            self.draw_had_target_volume = (
                self.near_aliquot(p.states["PipetteLiquid"].volume_ml)
                and self.near_aliquot(self.aspirated_ml))
        self.was_aspiration_armed = armed

    def update_transfers(self):
        p = self.process
        finished_blowout_into_flask = False
        for event in reversed(p.events):
            if event["time_s"] != p.time_s:
                break
            key = (event.get("source"), event.get("destination"))
            if key == ("AcidBottle", "PipetteLiquid"):
                self.aspirated_ml += event["volume_ml"]
            elif key == ("PipetteLiquid", "Flask1"):
                self.dispensed_ml += event["volume_ml"]
                if (event.get("reason") == "actual_plunger_blowout_stroke"
                        and p.pipette_meter.second_latched):
                    finished_blowout_into_flask = True
            elif key == ("Burette", "Flask1"):
                self.titrant_ml += event["volume_ml"]
        return finished_blowout_into_flask

    def record(self, key, passed, evidence, final=False):
        observed = {**evidence, "time_s": self.process.time_s}
        self.latest_by_criterion[key] = observed
        if passed:
            if final or key not in self.passed:
                self.passed[key] = observed
        elif final:
            self.passed.pop(key, None)

    def observe(self):
        p = self.process
        finished_blowout_into_flask = self.update_transfers()
        loaded = p.states["PipetteLiquid"].volume_ml
        sample = p.states["Flask1"]

        tip = p._native_pose("PipettorTip")[0]
        dx, dy, height = tip - p.opening("AcidBottle")
        offset = math.hypot(dx, dy)
        mouth_radius = .9 * p.meta["objects"]["AcidBottle"]["opening_radius_m"]
        aligned = offset <= mouth_radius and 0 < height <= .18
        self.record(CRITERIA[0], aligned, {
            "tip_offset_m": offset, "tip_height_m": float(height),
            "mouth_radius_m": mouth_radius, "receiver": "AcidBottle",
        })

        self.track_aspiration(CRITERIA[0] in self.passed)
        at_rest = p.pipette_meter.at_rest(p.pipette_plunger_m)
        clearance = self.acid_surface_clearance() if self.completed_draw_in_acid and at_rest else None
        drew_aliquot = (
            self.prepressed_in_air and self.draw_had_target_volume
            and clearance is not None and clearance > 0.
            and self.near_aliquot(loaded) and self.near_aliquot(self.aspirated_ml)
        )
        self.record(CRITERIA[1], drew_aliquot, {
            "sample_ml": loaded, "acid_aspirated_ml": self.aspirated_ml,
            "first_stop_above_acid": self.prepressed_in_air,
            "return_completed_in_acid": self.completed_draw_in_acid,
            "plunger_at_rest": at_rest, "tip_above_liquid_m": clearance,
        })

        dx, dy, height = tip - p.opening("Flask1")
        offset = math.hypot(dx, dy)
        mouth_radius = .9 * p.meta["objects"]["Flask1"]["opening_radius_m"]
        in_flask_position = offset <= mouth_radius and 0 < height <= .18
        catcher = p._receiver(tip) if in_flask_position else None
        over_flask = (
            in_flask_position and catcher == "Flask1" and self.near_aliquot(loaded)
        )
        self.record(CRITERIA[2], over_flask, {
            "tip_offset_m": offset, "tip_height_m": float(height),
            "mouth_radius_m": mouth_radius, "catch_receiver": catcher,
            "sample_ml": loaded,
        })

        dispensed = (
            finished_blowout_into_flask and self.near_aliquot(self.dispensed_ml)
            and loaded <= .10
        )
        self.record(CRITERIA[3], dispensed, {
            "sample_delivered_ml": self.dispensed_ml,
            "pipette_residual_ml": loaded,
            "second_stop_blowout_into_flask": finished_blowout_into_flask,
            "plunger_displacement_m": p.pipette_plunger_m,
        })

        dx, dy, drop = p.point("Burette", [0, 0, 0]) - p.opening("Flask1")
        offset = math.hypot(dx, dy)
        mouth_radius = .9 * p.meta["objects"]["Flask1"]["opening_radius_m"]
        valve = p.valve_angle_deg()
        ready = (
            offset <= mouth_radius and 0 < drop < .25 and valve <= 1
            and self.titrant_ml == 0 and sample.base_mol == 0
        )
        reading = p._burette_reading()["calibrated_reading_ml"] if ready else None
        positioned = reading is not None and math.isfinite(reading)
        if positioned:
            self.initial_reading = reading
        self.record(CRITERIA[4], positioned, {
            "outlet_offset_m": offset, "outlet_height_m": float(drop),
            "mouth_radius_m": mouth_radius, "valve_angle_deg": valve,
            "titrant_into_flask_ml": self.titrant_ml, "flask_base_mol": sample.base_mol,
            "initial_reading_ml": reading,
        })

        position = np.r_[p._native_pose("Flask1")[0][:2], p.opening("Flask1")[:2]]
        if self.mixing_min is None:
            self.mixing_min = position.copy()
            self.mixing_max = position.copy()
            self.outward_min = np.zeros_like(position)
            self.outward_max = np.zeros_like(position)
        self.reversal_m = max(self.reversal_m, float(np.maximum(
            np.minimum(self.outward_max, self.mixing_max - position),
            np.minimum(self.outward_min, position - self.mixing_min)).max()))
        self.mixing_min = np.minimum(position, self.mixing_min)
        self.mixing_max = np.maximum(position, self.mixing_max)
        self.outward_min = np.maximum(self.outward_min, self.mixing_max - position)
        self.outward_max = np.maximum(self.outward_max, position - self.mixing_min)
        valve = p.valve_angle_deg()
        excess_mol = sample.base_mol - sample.acid_mol
        pink = (
            sample.indicator_ml > 0
            and 10**(-5.8) * sample.volume_ml / 1000 <= excess_mol
            <= self.tolerance * sample.acid_mol
        )
        if pink and valve <= 1 and self.titrant_ml > 0:
            if self.hold_from is None:
                self.hold_from = p.time_s
        else:
            self.hold_from = None
        hold = 0. if self.hold_from is None else p.time_s - self.hold_from
        inventory_loss = self.initial_burette - p.states["Burette"].volume_ml
        evidence = {
            "valve_angle_deg": valve, "pale_pink": pink, "closed_endpoint_s": hold,
            "flask_mixing_reversal_m": self.reversal_m, "titrant_into_flask_ml": self.titrant_ml,
            "burette_inventory_loss_ml": inventory_loss, "initial_reading_ml": self.initial_reading,
        }
        endpoint = (
            self.initial_reading is not None
            and hold + 1e-9 >= p.parameters["endpoint_stability_s"]
            and self.reversal_m >= .001
            and abs(inventory_loss - self.titrant_ml) <= .01
        )
        if endpoint:
            final = p._burette_reading()["calibrated_reading_ml"]
            evidence["final_reading_ml"] = final
            endpoint = final is not None and math.isfinite(final) and final > self.initial_reading
            if endpoint:
                delivery = final - self.initial_reading
                evidence.update(
                    titrant_ml=delivery,
                    concentration_mol_l=p.parameters["standard_base_mol_l"] * delivery / self.target_ml,
                )
        self.record(CRITERIA[5], endpoint, evidence, final=True)

    def result(self):
        checks = {}
        for key in CRITERIA:
            passed = key in self.passed
            evidence = self.passed.get(key, self.latest_by_criterion.get(key, {}))
            checks[key] = {
                "passed": passed,
                "evidence": {"status": "passed" if passed else "failed", **deepcopy(evidence)},
            }
        return {
            "scoring_policy": "independent_progress",
            "success": all(entry["passed"] for entry in checks.values()),
            "scoring_checks": checks,
        }
