"""Score each laboratory operation from conserved inventories and physical contact."""

import math

import numpy as np

from simbench.workcell.native_session import HZ

CRITERIA = (
    "add_water", "dissolve_salt", "rinse_stirring_rod", "park_stirring_rod", "transfer_solution",
    "first_beaker_rinse", "second_beaker_rinse", "transfer_rod_washings", "rinse_funnel",
    "coarse_fill", "park_funnel", "aspirate_water", "read_meniscus", "seat_stopper",
    "mix_by_inversion", "release_finished_flask",
)


class Checks:
    def __init__(self, runtime, solution):
        self.r, self.solution = runtime, solution
        self.completed, self.observed, self.ticks = {}, {}, {}
        self.previous_flask_ml = self.previous_beaker_ml = self.previous_funnel_ml = 0.
        self.beaker_rinse_start = self.rod_rinse_start = self.funnel_rinse_start = None
        self.beaker_rinse_index = self.beaker_drain_ticks = 0
        self.rod_moved = False

    def _credit(self, key, valid, dwell, tick, evidence):
        ticks = self.ticks.get(key, 0) + 1 if valid else 0
        self.ticks[key] = ticks
        sample = dict(sim_time_s=tick / HZ, stable_s=ticks / HZ, **evidence)
        self.observed[key] = sample
        if ticks >= max(1, math.ceil(dwell * HZ)):
            self.completed[key] = sample

    def _beaker_rinses(self, tick, stable_beaker, stable_funnel, evidence):
        model = self.solution
        w, s = model.water, model.salt
        main = model.poured_to_funnel_ml["beaker"]
        water = model.wash_delivered_ml.get("beaker", 0.)
        drained = w["beaker"] < .10 and w["funnel"] < .10
        if self.beaker_rinse_start is None:
            if drained and main > model.cfg["rinse_ml"] + .20 and s["flask"] > 0:
                self.beaker_rinse_start = (water, w["flask"], main)
            return
        if self.beaker_rinse_index == 2:
            return
        start_water, start_flask, start_pour = self.beaker_rinse_start
        added, gained, poured = water - start_water, w["flask"] - start_flask, main - start_pour
        quiet = drained and added >= .10 and stable_beaker and stable_funnel
        self.beaker_drain_ticks = self.beaker_drain_ticks + 1 if quiet else 0
        key = ("first_beaker_rinse", "second_beaker_rinse")[self.beaker_rinse_index]
        valid = (abs(added - model.cfg["rinse_ml"]) <= .20 + 1e-9 and gained >= added - .25
                 and poured >= added - .25)
        finished = self.beaker_drain_ticks >= math.ceil(.15 * HZ)
        self._credit(key, finished and valid, 0, tick, dict(evidence, rinse_water_ml=added,
                     beaker_poured_into_funnel_ml=poured, flask_gain_ml=gained, drained=finished))
        if finished:
            self.beaker_rinse_start = (water, w["flask"], main)
            self.beaker_rinse_index += 1
            self.beaker_drain_ticks = 0

    def observe(self, tick):
        if len(self.completed) == len(CRITERIA):
            return
        r, model = self.r, self.solution
        cfg = model.cfg
        w, s = model.water, model.salt
        stable_inventory = abs(w["flask"] - self.previous_flask_ml) < 1e-8
        stable_beaker = abs(w["beaker"] - self.previous_beaker_ml) < 1e-8
        stable_funnel = abs(w["funnel"] - self.previous_funnel_ml) < 1e-8
        self.previous_flask_ml = w["flask"]
        self.previous_beaker_ml = w["beaker"]
        self.previous_funnel_ml = w["funnel"]
        if self.rod_rinse_start is None and model.rod_rinsed_g > 0:
            self.rod_rinse_start = (w["rinse"], w["flask"], model.poured_to_funnel_ml["rinse"])
        if self.funnel_rinse_start is None and s["flask"] > 0 and any(model.poured_to_funnel_ml.values()):
            self.funnel_rinse_start = (model.wash_delivered_ml.get("funnel", 0.), w["flask"])
        evidence = {
            "beaker_ml": w["beaker"], "flask_ml": w["flask"], "funnel_ml": w["funnel"],
            "rinse_cup_ml": w["rinse"], "dropper_ml": w["dropper"],
            "undissolved_salt_g": model.undissolved, "salt_in_flask_g": s["flask"],
            "landed_drops": model.drops, "spilled_ml": w["spilled"],
        }
        self._beaker_rinses(tick, stable_beaker, stable_funnel, evidence)
        for key in CRITERIA:
            if key in self.completed or key in ("first_beaker_rinse", "second_beaker_rinse"):
                continue
            valid, dwell, details = self._evaluate(key, stable_inventory, stable_beaker)
            self._credit(key, valid, dwell, tick, dict(evidence, **details))

    def _evaluate(self, key, stable_inventory, stable_beaker):
        r, model = self.r, self.solution
        cfg = model.cfg
        w, s = model.water, model.salt
        turns = abs(model.stir_angle) / math.tau
        in_volume = abs(w["flask"] - cfg["target_ml"]) <= cfg["volume_tolerance_ml"]
        evidence = {}
        dwell = 0.
        if key == "add_water":
            valid = abs(w["beaker"] - cfg["initial_water_ml"]) <= 1.0 and stable_beaker
            dwell = .15
        elif key == "dissolve_salt":
            valid = w["beaker"] > 0 and model.undissolved <= .0001 and turns >= 3.9
            evidence["stirring_turns"] = turns
        elif key == "rinse_stirring_rod":
            valid = model.rod_rinsed_g > 0 and model.rod_filmg == 0.
            evidence.update(rod_salt_recovered_g=model.rod_rinsed_g,
                            film_salt_remaining_g=model.rod_filmg, submerged_s=model.rinse_immersion_s)
        elif key == "park_stirring_rod":
            position, rotation = r.pose("rod")
            seat = np.asarray(r.meta["objects"]["rod_rest"]["position_m"]) + [0, 0, .014]
            offset = position + rotation.apply([-.097, 0, .003]) - seat
            radial = float(np.linalg.norm(offset[:2]))
            upright = float(rotation.apply([1, 0, 0])[2])
            held = bool(r.contact_fingers("rod", .15))
            at_rest = radial <= .008 and abs(offset[2]) <= .005 and upright >= .95
            self.rod_moved |= held and not at_rest
            valid = self.rod_moved and at_rest and not held
            evidence.update(rod_tip_radial_error_mm=radial * 1000, rod_tip_height_error_mm=abs(offset[2]) * 1000,
                            upright_axis_cosine=upright, held=held, previously_moved=self.rod_moved)
        elif key == "transfer_solution":
            valid = s["flask"] >= .985 and w["beaker"] < .10 and w["funnel"] < .10
        elif key == "transfer_rod_washings":
            if self.rod_rinse_start is None:
                return False, 0., evidence
            volume, flask_start, pour_start = self.rod_rinse_start
            poured = model.poured_to_funnel_ml["rinse"] - pour_start
            valid = (w["rinse"] < .030 and w["funnel"] < .10 and poured >= volume - .15
                     and w["flask"] - flask_start >= volume - .15)
            evidence.update(rod_washings_poured_into_funnel_ml=poured, original_washings_ml=volume)
        elif key == "rinse_funnel":
            if self.funnel_rinse_start is None:
                return False, 0., evidence
            water_start, flask_start = self.funnel_rinse_start
            rinsed = model.wash_delivered_ml.get("funnel", 0.) - water_start
            valid = rinsed >= cfg["funnel_rinse_ml"] - .15 and w["flask"] - flask_start >= 2.8 and w["funnel"] < .10
            evidence["funnel_rinse_water_ml"] = rinsed
        elif key in ("coarse_fill", "read_meniscus"):
            height = model.vessels["flask"].upright_level(w["flask"])
            upright = r.pose("flask")[1].apply([0, 0, 1])[2] > .995
            evidence["meniscus_height_mm"] = 1000 * height
            if key == "coarse_fill":
                held = bool(r.contact_fingers("wash", .18))
                valid = upright and .119 <= height <= .121 and w["flask"] < cfg["target_ml"] and not held and w["funnel"] < .10
                evidence["wash_bottle_held"] = held
            else:
                valid = upright and in_volume and abs(height - .125) < .0008 and model.drops >= 2 and stable_inventory
                dwell = .33
        elif key == "park_funnel":
            point, rotation = r.pose("funnel")
            flask, _ = r.pose("flask")
            goal = np.asarray(r.meta["objects"]["funnel_stand_park"]["position_m"]) + [0, -.04, .097617]
            offset = point - goal
            radial = float(np.linalg.norm(offset[:2]))
            separation = float(np.linalg.norm(point[:2] - flask[:2]))
            upright = float(rotation.apply([0, 0, 1])[2])
            held = bool(r.contact_fingers("funnel", .15))
            valid = (separation > .05 and radial < .040 and abs(offset[2]) < .020 and upright > .97
                     and not held and w["funnel"] < .10)
            evidence.update(funnel_flask_separation_mm=separation * 1000, funnel_park_radial_error_mm=radial * 1000,
                            funnel_park_vertical_error_mm=abs(offset[2]) * 1000, held=held,
                            funnel_upright_axis_cosine=upright)
        elif key == "aspirate_water":
            deficit = cfg["target_ml"] - w["flask"]
            drawn = model.initial_makeup_ml - w["makeup"]
            valid = drawn >= .08 and w["dropper"] >= .08 and model.opposing("dropper")
            evidence.update(clean_water_drawn_ml=drawn, remaining_flask_deficit_ml=deficit)
        elif key == "seat_stopper":
            valid = model.seated()
            evidence["stopper_seated"] = bool(valid)
            dwell = .25
        elif key == "mix_by_inversion":
            valid = model.flask_mix_turns >= cfg["inversions"] and model.seated()
            evidence.update(inversions=model.flask_mix_turns, stopper_seated=bool(model.seated()))
        else:
            rest = r.meta["finished_flask_rest"]
            point, rotation = r.pose("flask")
            offset = point - np.asarray(rest["position_m"])
            horizontal, vertical = float(np.linalg.norm(offset[:2])), abs(float(offset[2]))
            support = r.resting_on("flask", rest["path"])
            hold = bool(r.contact_fingers("flask", .20))
            valid = (not hold and support and horizontal < rest["placement_radius_m"] and vertical < .0038
                     and rotation.apply([0, 0, 1])[2] > .997 and model.seated() and in_volume
                     and s["flask"] >= cfg["minimum_recovered_salt_g"])
            evidence.update(held=hold, supported=support, horizontal_error_mm=horizontal * 1000,
                            vertical_error_mm=vertical * 1000, stopper_seated=bool(model.seated()),
                            concentration_g_L=1000 * s["flask"] / w["flask"] if w["flask"] > 0 else None)
        return bool(valid), dwell, evidence

    def result(self):
        checks = {}
        for key in CRITERIA:
            passed = key in self.completed
            evidence = self.completed.get(key, self.observed.get(key, {}))
            checks[key] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress", "success": len(self.completed) == len(CRITERIA),
                "scoring_checks": checks}
