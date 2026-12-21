"""Score each salt-dissolution operation against its physical prerequisites."""

from math import hypot

STEP_IDS = (
    "stirred_dose_and_return",
    "rod_immersed",
    "ten_turns_five_seconds",
    "rod_returned_and_released",
    "still_dose_and_return",
)


def _under(path, root):
    return path == root or path.startswith(root + "/")


class Checks:
    def __init__(self, runtime):
        from model.process_model import GROUPS
        from model.validate import Validator

        self.group_index = {name: i for i, name in enumerate(GROUPS)}
        self.runtime = runtime
        self.measurements = Validator(runtime)
        self.measurements.a = self.measurements.a | {
            "stir_turns_tolerance": 0.5, "stir_duration_tolerance_s": 0.5,
        }
        self.completed = {}
        self.last = {}
        self.still_dose_started_in_order = None
        self.still_tip_travel_m = 0.0
        self.last_time_s = 0.0
        self.rod_moved = False
        self.observe()

    def _released_at_home(self, state, name, time_s):
        robot = self.runtime.meta["robot"]["root"]
        obj = self.runtime.meta["objects"][name]["root"]
        touching = any(
            stamp >= time_s - 0.06
            and ((_under(a, obj) and _under(b, robot)) or (_under(b, obj) and _under(a, robot)))
            for (a, b), stamp in self.measurements.contacts.items()
        )
        home = self.measurements._home(name, state)
        return bool(home), touching

    def _received_dose(self, group):
        model = self.runtime.model
        landed_in_target = (model.status[group] == 2) & (model.targets[group] == self.group_index[group])
        return float(landed_in_target.sum()) * model.mass

    def observe(self):
        state = self.runtime.read_state()
        t = state["time_s"]
        still = state["beakers"]["still"]
        self.still_tip_travel_m += still["rod_tip_speed_mps"] * (t - self.last_time_s)
        self.last_time_s = t
        if self.still_tip_travel_m > 0.020:
            self.completed.pop(4, None)
        if len(self.completed) == len(STEP_IDS):
            return
        ready_for_still_dose = 2 in self.completed and not any(self.runtime.model.rod_tip_immersed.values())
        if self.still_dose_started_in_order is None and still["received_g"] >= 0.05:
            self.still_dose_started_in_order = ready_for_still_dose

        for step in range(len(STEP_IDS)):
            if step not in self.completed:
                self._check_step(step, state, t, ready_for_still_dose)

    def _check_step(self, step, state, t, ready_for_still_dose):
        minimum = self.measurements.a["dose_delivered_min_g"]
        if step in (0, 4):
            group = "stirred" if step == 0 else "still"
            received = self._received_dose(group)
            home, touching = self._released_at_home(state, group + "_dose", t)
            comparable = True
            evidence = {"received_g": received, "cup_at_home": home, "cup_touched": touching}
            if step == 4:
                stirred_dose = self._received_dose("stirred")
                dose_difference = abs(received - stirred_dose)
                comparable = (stirred_dose >= minimum and ready_for_still_dose and self.still_dose_started_in_order is True
                              and self.still_tip_travel_m <= 0.020
                              and dose_difference <= len(self.runtime.model.status["still"]) * self.runtime.model.mass - minimum + 1e-9)
                evidence.update(stirred_delivered_g=stirred_dose, dose_difference_g=dose_difference,
                                ready_for_still_dose=ready_for_still_dose,
                                still_dose_started_in_order=self.still_dose_started_in_order,
                                still_immersed_tip_travel_m=self.still_tip_travel_m)
            passed = received >= minimum and home and not touching and comparable
        elif step in (1, 2):
            stirred = state["beakers"]["stirred"]
            tip = state["rod"]["tip_m"]
            center = state["objects"]["stirred_beaker"]["position_m"]
            radius = hypot(tip[0] - center[0], tip[1] - center[1])
            depth = stirred["water_level_m"] - tip[2]
            clearance = tip[2] - stirred["inner_floor_world_z_m"]
            immersed = depth >= self.measurements.a["immersion_min_m"] and clearance >= 0.001 and radius <= 0.030
            held = any(self.measurements.bilateral("rod", side) for side in ("left", "right"))
            evidence = {"tip_depth_m": depth, "bottom_clearance_m": clearance, "held": held}
            if step == 1:
                passed = immersed and held
            else:
                stirred_dose = self._received_dose("stirred")
                self.measurements._circle(t, tip, center, radius, immersed and held and stirred_dose >= minimum)
                evidence["stirred_delivered_g"] = stirred_dose
                window = self.measurements.circle_evidence
                passed = window is not None
                if window is not None:
                    evidence.update(window)
        else:
            home, touching = self._released_at_home(state, "rod", t)
            if not home and not self.rod_moved:
                self.rod_moved = any(self.measurements.bilateral("rod", side) for side in ("left", "right"))
            evidence = {"rod_at_home": home, "rod_touched": touching, "previously_moved": self.rod_moved}
            passed = self.rod_moved and home and not touching
        if passed:
            self.measurements.criteria[step] = True
            self.completed[step] = {"time_s": t, **evidence}
        else:
            self.last[step] = evidence

    def result(self):
        return {
            "scoring_policy": "independent_progress",
            "success": len(self.completed) == len(STEP_IDS),
            "scoring_checks": {
                name: {
                    "passed": i in self.completed,
                    "evidence": (
                        {"status": "passed", **self.completed[i]} if i in self.completed
                        else {"status": "failed", **self.last.get(i, {})}
                    ),
                }
                for i, name in enumerate(STEP_IDS)
            },
        }
