"""Score fountain preparation, gas confirmation and the water-jet observation."""
import numpy as np

from .preparation import DOSE_MASS_MG


class Checks:
    IDS = ("load_both_reagents", "seal_and_mix_generator", "collect_ammonia",
           "confirm_with_damp_litmus", "seat_fountain_stopper", "immerse_water_intake",
           "open_stopcock_valve", "squeeze_bulb_and_observe_fountain")

    def __init__(self, cell):
        self.cell = cell
        self.hz = cell.meta["physics_hz"]
        self.thresholds = cell.meta["configuration"]["task"]["acceptance"]
        self.center = np.asarray(cell.meta["objects"]["AmmoniaApparatus"]["sphere_center_world_m"])
        self.touched_closed_valve = False
        self.valve_closed_before_opening = False
        self.ready_last_tick = False
        self.first_trigger_valid = None
        self.completed = {}
        self.observed = {}
        self.dwell = [0] * len(self.IDS)

    def _record(self, index, valid, ticks, **measurements):
        self.dwell[index] = self.dwell[index] + 1 if valid else 0
        evidence = dict(sim_time_s=self.cell.steps / self.hz, stable_s=self.dwell[index] / self.hz,
                        **measurements)
        self.observed[index] = evidence
        if self.dwell[index] >= ticks:
            self.completed.setdefault(index, evidence)

    def sample(self):
        cell = self.cell
        p = cell.preparation.state()
        flow = cell.model.state()
        grasped = cell.preparation.grasped
        acc = self.thresholds
        gas_ready = p["collected_gas_fraction"] >= .96
        spoon_released = not grasped("Spoon")
        dose_ok = all(p["reagent_mass_mg"][name] >= target for name, target in DOSE_MASS_MG.items())
        self._record(0, dose_ok and spoon_released, 1, reagent_mass_mg=p["reagent_mass_mg"],
                     spilled_grains=p["spilled_grains"], spoon_released=spoon_released)
        self._record(1, p["generator_sealed"] and p["generator_press_depth_m"] >= .016 and p["mixed"], 1,
                     **{k: p[k] for k in ("generator_sealed", "generator_press_depth_m",
                                         "mix_travel_rad", "mix_peak_deg", "mix_sweep_m", "mixed")})
        self._record(2, gas_ready, 1,
                     **{k: p[k] for k in ("collected_gas_fraction", "air_displacement_s", "collector_tip_offset_m")})

        outlet = p["collector_tip_offset_m"]
        outlet_clear = bool(outlet[2] <= 0. or np.linalg.norm(outlet[:2]) >= .0094)
        paper_released = not grasped("TestPaper")
        litmus_ok = (p["litmus_wetted"] and p["litmus_blue_fraction"] >= .995
                     and p["litmus_exposure_s"] >= 9.5)
        self._record(3, litmus_ok and paper_released and outlet_clear, 1,
                     **{k: p[k] for k in ("litmus_wetted", "litmus_wet_length_m",
                                         "litmus_blue_fraction", "litmus_exposure_s")},
                     paper_released=paper_released, generator_outlet_clear=outlet_clear)
        stopper_released = not grasped("FountainStopper")
        self._record(4, gas_ready and outlet_clear and p["fountain_sealed"]
                     and p["fountain_press_depth_m"] >= .007 and stopper_released, 30,
                     **{k: p[k] for k in ("fountain_sealed", "fountain_press_depth_m", "fountain_seal_engagement_m")},
                     stopper_released=stopper_released, collected_gas_ready=gas_ready, generator_outlet_clear=outlet_clear)
        self._record(5, p["intake_released_under_water"], 30,
                     intake_submerged=p["intake_submerged"],
                     intake_released_under_water=p["intake_released_under_water"])

        held_valve = grasped("StopcockHandle")
        held_bulb = grasped("InitiatorBulb")
        closed = not flow["stopcock_open"]
        self.valve_closed_before_opening |= closed
        if closed:
            self.touched_closed_valve |= held_valve
        open_at_target = flow["stopcock_open"] and abs(flow["stopcock_angle_deg"]) >= acc["stopcock_open_deg_min"]
        prepared = (gas_ready and p["fountain_sealed"] and p["intake_released_under_water"]
                    and self.touched_closed_valve and open_at_target and not held_valve)
        self._record(6, prepared, 1,
                     **{k: flow[k] for k in ("stopcock_angle_deg", "max_stopcock_deg", "stopcock_open")},
                     valve_contact=self.touched_closed_valve, valve_released=not held_valve,
                     valve_closed_before_opening=self.valve_closed_before_opening,
                     fountain_sealed=p["fountain_sealed"],
                     intake_released_under_water=p["intake_released_under_water"])
        if flow["initiator_triggered"] and self.first_trigger_valid is None:
            self.first_trigger_valid = bool(self.ready_last_tick and prepared)
        self.ready_last_tick = prepared
        released_after_trigger = bool(self.first_trigger_valid and not held_bulb)
        valid = (released_after_trigger and p["fountain_sealed"] and p["intake_submerged"]
                 and open_at_target and not held_valve
                 and flow["fountain_time_s"] >= acc["fountain_observe_s_min"]
                 and flow["flask_ml"] >= acc["fountain_transferred_ml_min"])
        self._record(7, valid, 1,
                     **{k: flow[k] for k in ("fountain_time_s", "flask_ml", "beaker_ml",
                                            "volume_error_ml", "spilled_ml", "max_initiator_squeeze")},
                     hand_distances_m={side: float(np.linalg.norm(np.asarray(hand["position_m"]) - self.center))
                                       for side, hand in cell._group_states("hands").items()},
                     initiator_squeezed_while_grasped=flow["initiator_triggered"],
                     initiation_out_of_order=self.first_trigger_valid is False,
                     initiator_released_after_trigger=released_after_trigger,
                     fountain_sealed=p["fountain_sealed"], intake_submerged=p["intake_submerged"],
                     valve_open=flow["stopcock_open"], valve_released=not held_valve, bulb_released=not held_bulb)

    def result(self):
        checks = {}
        for i, key in enumerate(self.IDS):
            passed = i in self.completed
            evidence = dict(self.completed.get(i, self.observed[i]), status="passed" if passed else "failed")
            checks[key] = {"passed": passed, "evidence": evidence}
        return {"scoring_policy": "independent_progress", "success": all(x["passed"] for x in checks.values()),
                "scoring_checks": checks}

