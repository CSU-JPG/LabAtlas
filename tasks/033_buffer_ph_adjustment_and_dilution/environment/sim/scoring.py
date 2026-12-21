"""Physical checks for pH adjustment, filling and sealed inversion."""

import math
from pathlib import Path

from simbench.workcell.native_session import HZ
from simbench.config.task_config import load_task_config

CRITERIA = ("pick_dispenser", "adjust_ph", "return_dispenser", "stop_stirring", "park_electrode",
            "transfer_buffer", "fill_to_mark", "seat_stopper", "invert_and_return")


class Checks:
    def __init__(self, parameters, validation):
        self.exp = parameters
        self.config = validation
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.volume_error_ml = task.relative_tolerance_for(parameters["final_volume_ml"])
        self.dose_error_ml = task.relative_tolerance_for(parameters["dose_ml"])
        self.ticks = dict.fromkeys(CRITERIA, 0)
        self.completed = {}
        self.latest = {}
        self.dispenser_lifted = False
        self.electrode_cleared = False
        self.inverted_ticks = 0
        self.inversions = 0
        self.inversion_qualified = False
        self.inversion_sealed = False

    def observe(self, tick, obs, process):
        if len(self.completed) == len(CRITERIA):
            return
        e, v = self.exp, self.config
        picked = obs["dispenser_grasped"] and obs["dispenser_lift_m"] > .025
        self.dispenser_lifted |= picked
        self.electrode_cleared |= obs["electrode_tip_clear_beaker"]
        fill_ok = abs(process["flask_ml"] - e["final_volume_ml"]) <= self.volume_error_ml + 1e-12
        dose_ok = (process["doses"] == process["cycles"] == 1
                   and abs(process["delivered_ml"] - e["dose_ml"]) <= self.dose_error_ml + 1e-12)
        sealed_and_filled = obs["sealed"] and not obs["funnel_inserted"] and fill_ok
        tilt = math.degrees(math.acos(max(-1., min(1., obs["flask_axis_z"]))))
        upright = tilt <= v["upright_tolerance_deg"]
        self.inversion_sealed &= sealed_and_filled
        at_inversion = self.inversion_sealed and tilt >= e["invert_min_deg"]
        self.inverted_ticks = self.inverted_ticks + 1 if at_inversion else 0
        self.inversion_qualified |= self.inverted_ticks >= math.ceil(e["inverted_dwell_s"] * HZ)
        if upright:
            self.inversions += int(self.inversion_sealed and self.inversion_qualified)
            if not self.inversion_sealed:
                self.inversions = 0
            self.inversion_qualified = False
            self.inversion_sealed = sealed_and_filled
        valid = {
            "pick_dispenser": picked,
            "adjust_ph": (dose_ok and process["ph_stable_s"] >= e["ph_stability_s"]
                          and abs(process["ph"] - e["target_ph"]) <= e["ph_tolerance"]),
            "return_dispenser": (self.dispenser_lifted and obs["dispenser_in_stand"]
                                 and not obs["dispenser_finger_contact"] and obs["dispenser_speed_m_s"] < .01),
            "stop_stirring": not process["stirring"] and process["stop_touches"] > 0,
            "park_electrode": (self.electrode_cleared and obs["electrode_in_stand"]
                               and not obs["electrode_finger_contact"] and not obs["electrode_immersed"]),
            "transfer_buffer": (process["beaker_ml"] <= v["transfer_residual_ml"]
                                and process["flask_buffer_ml"] >= e["initial_volume_ml"] + e["dose_ml"] - v["transfer_residual_ml"]),
            "fill_to_mark": fill_ok and not obs["wash_squeezed"],
            "seat_stopper": sealed_and_filled and obs["stopper_press_contact"],
            "invert_and_return": self.inversions == 1 and sealed_and_filled and upright,
        }
        self.latest = dict(
            sim_time_s=tick / HZ, ph=process["ph"], ph_in_range_s=process["ph_stable_s"],
            dose_ml=process["delivered_ml"], doses=process["doses"], stirring=process["stirring"],
            dispenser_height_mm=obs["dispenser_lift_m"] * 1000,
            dispenser_grasped=obs["dispenser_grasped"], dispenser_in_stand=obs["dispenser_in_stand"],
            electrode_immersed=obs["electrode_immersed"], electrode_in_stand=obs["electrode_in_stand"],
            beaker_ml=process["beaker_ml"], flask_ml=process["flask_ml"], flask_buffer_ml=process["flask_buffer_ml"],
            wash_bottle_squeezed=obs["wash_squeezed"], spill_ml=process["spill_ml"],
            funnel_inserted=obs["funnel_inserted"], stopper_seated=obs["sealed"],
            stopper_depth_mm=obs["stopper_depth_m"] * 1000, flask_tilt_deg=tilt,
            inversion_count=self.inversions,
        )
        for key, condition in valid.items():
            if key in self.completed:
                continue
            self.ticks[key] = self.ticks[key] + 1 if condition else 0
            minimum = 1 if key == "adjust_ph" else math.ceil(v["stable_dwell_s"] * HZ)
            if self.ticks[key] >= minimum:
                self.completed[key] = self.latest | dict(status="passed", stable_s=self.ticks[key] / HZ)

    def result(self):
        checks = {}
        for key in CRITERIA:
            passed = key in self.completed
            if passed:
                evidence = self.completed[key]
            else:
                status = "failed" if self.latest else "blocked"
                evidence = self.latest | dict(status=status, stable_s=self.ticks[key] / HZ)
            checks[key] = {"passed": passed, "evidence": evidence}
        return {"success": len(self.completed) == len(CRITERIA), "scoring_checks": checks}
