"""Grade each physical part of the gas volume observation."""
from collections import defaultdict
from . import apparatus_spec as S


STEPS = ('marker1_aligned', 'cradle_tilted_and_poured', 'upright_released_observing', 'marker2_aligned', 'marker2_locked', 'withdrawn_and_verified')


class Judge:
    def __init__(self, cfg):
        self.cfg = cfg["apparatus"]
        self.events = {}
        self.peak_contacts = defaultdict(float)
        self.touched_plunger = False
        self.pour_hold_t = 0.
        self.plunger_settle_t = 0.
        self.plunger_settled = False
        self.marker2_contact_seen = False
        self.final_hold_t = 0.

    def _peak(self, component):
        return max(self.peak_contacts[f"{side}_robot:{component}"] for side in ("left", "right"))

    def _record(self, index, t, **detail):
        name = STEPS[index]
        if name not in self.events:
            event = {"stage": name, "time_s": round(t, 4), **detail}
            self.events[name] = event
            print("VERIFIED:", event, flush=True)

    def sample(self, dt, t, state, contacts):
        for name, force in contacts.items():
            self.peak_contacts[name] = max(force, self.peak_contacts[name])
        cth = float(self.cfg["contact_threshold_n"])
        mtol = float(self.cfg["marker_tolerance_m"])
        plunger_force = sum(contacts.get(f"{side}_robot:plunger", 0.) for side in ("left", "right"))
        self.touched_plunger |= plunger_force > cth
        any_contact = any(force > cth for force in contacts.values())
        upright = abs(state["cradle_deg"]) <= float(self.cfg["cradle_upright_tol_deg"])
        gas_path = state["gas_path_intact"]
        m1_err = abs(state["marker1_x_m"] - S.PLUNGER_INITIAL_X)
        m2_err = abs(state["marker2_x_m"] - state["plunger_x_m"])
        locked = state["lock_deg"] >= float(self.cfg["lock_engaged_min_deg"]) and state["lock_braked"]
        if (self._peak("cradle_base") > cth and self._peak("marker1") > cth
                and m1_err <= mtol and abs(state["plunger_x_m"] - S.PLUNGER_INITIAL_X) <= mtol
                and state["gas_produced_ml"] <= .1 and not self.touched_plunger):
            self._record(0, t, marker1_ml=state["marker1_ml"], plunger_ml=state["plunger_ml"], error_mm=m1_err * 1000.)

        at_stop = state["cradle_deg"] >= float(self.cfg["cradle_stop_min_deg"])
        self.pour_hold_t = self.pour_hold_t + dt if at_stop and self._peak("cradle") > cth else 0.
        if (self.pour_hold_t >= float(self.cfg["pour_hold_s"]) and state["powder_in_vial"] <= .05
                and self._peak("cradle_base") > cth):
            self._record(1, t, cradle_deg=state["cradle_deg"], powder_in_vial=state["powder_in_vial"],
                         gas_produced_ml=state["gas_produced_ml"])
        if (upright and not any_contact and state["plunger_ml"] - S.PLUNGER_INITIAL_ML >= 8.
                and state["gas_produced_ml"] > 0. and gas_path and not self.touched_plunger):
            self._record(2, t, cradle_deg=state["cradle_deg"], plunger_ml=state["plunger_ml"],
                         gas_rate_ml_s=state["gas_rate_ml_s"])

        reaction_complete = state["reacted_fraction"] >= .96
        plunger_still = abs(state["plunger_vel_m_s"]) <= float(self.cfg["plunger_settle_speed_m_s"])
        if not (plunger_still and reaction_complete and gas_path):
            self.plunger_settled = self.marker2_contact_seen = False
            self.plunger_settle_t = 0.
        elif not self.plunger_settled:
            self.plunger_settle_t = self.plunger_settle_t + dt if not any_contact else 0.
            self.plunger_settled = self.plunger_settle_t >= float(self.cfg["plunger_settle_window_s"])
        else:
            self.marker2_contact_seen |= any(contacts.get(f"{side}_robot:marker2", 0.) > cth
                                             for side in ("left", "right"))
        if (self.plunger_settled and self.marker2_contact_seen and m2_err <= mtol
                and not self.touched_plunger):
            self._record(3, t, marker2_ml=state["marker2_ml"], plunger_ml=state["plunger_ml"],
                         error_mm=m2_err * 1000.)
        if self._peak("reading_rail") > cth and self._peak("lock_lever") > cth and locked:
            self._record(4, t, lock_deg=state["lock_deg"], marker2_ml=state["marker2_ml"],
                         rail_peak_N=self._peak("reading_rail"))

        good = (not any_contact and upright and locked and gas_path and self.plunger_settled
                and m1_err <= mtol and m2_err <= mtol and not self.touched_plunger)
        self.final_hold_t = self.final_hold_t + dt if good else 0.
        if self.final_hold_t + 1e-9 >= float(self.cfg["final_hold_s"]):
            self._record(5, t, marker1_ml=state["marker1_ml"], marker2_ml=state["marker2_ml"],
                         measured_gas_volume_ml=state["marker2_ml"] - state["marker1_ml"],
                         plunger_final_ml=state["plunger_ml"], lock_deg=state["lock_deg"],
                         gas_path_intact=gas_path)

    def result(self, state):
        checks = {}
        for step in STEPS:
            passed = step in self.events and (step != STEPS[-1] or not self.touched_plunger)
            evidence = self.events[step] if passed else {
                "state": state, "peak_contacts_N": dict(self.peak_contacts),
                "robot_touched_plunger": self.touched_plunger,
            }
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
