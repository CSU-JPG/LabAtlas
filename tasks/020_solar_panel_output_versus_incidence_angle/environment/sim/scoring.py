"""Score actual lamp operation, detent movements and both voltage readings independently."""
import math

from model.trainer import ENGAGED_TRAVEL, PIN_CLEAR_TRAVEL, UNLOCK_TRAVEL

STEPS = ("lamp_on", "normal_locked", "normal_observed", "oblique_locked", "oblique_observed", "lamp_off")
ANGLES = ((0., "normal"), (60., "oblique"))


class Checks:
    def __init__(self, cfg, hz):
        self.cfg = cfg
        self.hz = hz
        self.last_signed = None
        self.last_latched_angle = cfg["initial_incidence_deg"]
        self.previous_lamp = False
        self.switch_events = {}
        self.turn_start = None
        self.turn = 0.
        self.unlock_ticks = 0
        self.unlock_seen = False
        self.turns_to_detent = {}
        self.ticks = dict.fromkeys(STEPS, 0)
        self.completed = {}
        self.observed = {}

    def _credit(self, step, valid, duration, tick, **data):
        self.ticks[step] = self.ticks[step] + 1 if valid else 0
        evidence = dict(sim_time_s=tick / self.hz, stable_s=self.ticks[step] / self.hz, **data)
        self.observed[step] = evidence
        if self.ticks[step] >= math.ceil(duration * self.hz):
            self.completed.setdefault(step, evidence)

    def _track_turn(self, state, seated, quiet, angle):
        c = self.cfg
        signed = state["signed"]
        pin = state["latch_m"]
        forces = state["forces"]
        grip = any(forces[part] > c["grip_contact_n"] for part in
                   ("Thumb", "grip_th", "grip_ff", "grip_mf", "grip_rf", "grip_lf"))
        if pin >= PIN_CLEAR_TRAVEL - .000005:
            if self.turn_start is None:
                self.turn_start = self.last_latched_angle
            if self.last_signed is not None:
                self.turn += signed - self.last_signed
            self.unlock_ticks = self.unlock_ticks + 1 if grip and pin >= UNLOCK_TRAVEL else 0
            self.unlock_seen |= self.unlock_ticks / self.hz >= c["grasp_and_unlock_s"]
        elif seated:
            # A latched detent ends the movement; a partially opened pin does not.
            if self.turn_start is not None:
                for target, name in ANGLES:
                    distance = target - self.turn_start
                    required = max(5., abs(distance) - max(5., .14 * abs(distance)))
                    travel = self.turn if distance >= 0. else -self.turn
                    if (self.unlock_seen and abs(angle - target) <= c["angle_tolerance_deg"]
                            and travel >= required):
                        self.turns_to_detent[name] = {"unlock_measured": True, "supported_turn_deg": travel,
                                                      "starting_angle_deg": self.turn_start,
                                                      "required_turn_deg": required}
                self.turn_start = None
                self.turn = 0.
                self.unlock_ticks = 0
                self.unlock_seen = False
            if quiet:
                self.last_latched_angle = angle
        else:
            self.unlock_ticks = 0
        self.last_signed = signed

    def observe(self, tick, state):
        c = self.cfg
        angle = state["angle_deg"]
        forces = state["forces"]
        latch = state["latch_m"]
        seated = latch <= ENGAGED_TRAVEL
        released = state["button_m"] < c["release_travel_m"]
        quiet = abs(state["panel_speed_deg_s"]) <= c["settling_velocity_deg_s"]
        clear = state["beam_clear"] and state["hand_clearance_m"] >= c["withdrawal_m"]
        still = state["hand_speed_m_s"] <= c["still_hand_speed_m_s"]
        unloaded = all(force < c["grip_contact_n"] for name, force in forces.items() if name != "Lamp")
        voltage = state["voltage_v"]
        lamp = state["lamp"]
        evidence = dict(angle_deg=angle, pin_travel_m=latch, voltage_v=voltage,
                        power_w=voltage**2/c["load_ohm"], hand_clearance_m=state["hand_clearance_m"], lamp_on=lamp)
        if (lamp != self.previous_lamp and state["button_m"] >= c["trigger_travel_m"]
                and forces["Lamp"] >= c["contact_threshold_n"]):
            self.switch_events[lamp] = dict(switch_tick=tick, button_travel_m=state["button_m"],
                                            button_contact_n=forces["Lamp"])
        self.previous_lamp = lamp
        self._track_turn(state, seated, quiet, angle)
        self._credit("lamp_on", lamp and True in self.switch_events and released and state["beam_clear"],
                     .12, tick, **evidence, **self.switch_events.get(True, {}))
        for target, name in ANGLES:
            at_detent = abs(angle - target) <= c["angle_tolerance_deg"] and seated and quiet
            turn = self.turns_to_detent.get(name)
            self._credit(name + "_locked", at_detent and unloaded and turn is not None, .12, tick,
                         **evidence, **(turn or {"unlock_measured": False, "supported_turn_deg": 0.}))
            self._credit(name + "_observed", lamp and at_detent and unloaded and clear and still,
                         c["observation_s"], tick, **evidence)
        self._credit("lamp_off", not lamp and False in self.switch_events and released and seated and quiet and clear
                     and still and abs(angle - 60.) <= c["angle_tolerance_deg"],
                     .12, tick, **evidence, **self.switch_events.get(False, {}))

    def result(self):
        checks = {}
        for step in STEPS:
            passed = step in self.completed
            sample = self.completed.get(step, self.observed.get(step, {}))
            if step == "lamp_off":
                passed = passed and self.ticks["lamp_off"] > 0
                if not passed:
                    sample = self.observed.get(step, {})
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **sample}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
