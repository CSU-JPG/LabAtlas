"""Score each measured resonance and the corresponding physical controls."""

import math

from simbench.workcell.native_session import HZ

STEPS = ("dial_m1", "enable_m1", "observe_m1", "disable_m1",
         "dial_m2", "enable_m2", "observe_m2", "disable_m2", "ringdown")
MODES = {1: (-35, 2), 2: (35, 4)}


class Checks:
    def __init__(self):
        self.completed, self.observed, self.ticks = {}, {}, {}
        self.was_on = False
        self.driven_mode = self.stopped_mode = self.press = None

    def _credit(self, key, valid, seconds, tick, evidence):
        if key in self.completed:
            return
        count = self.ticks.get(key, 0) + 1 if valid else 0
        self.ticks[key] = count
        observed = dict(sim_time_s=tick / HZ, stable_s=count / HZ, **evidence)
        if count / HZ >= self.observed.get(key, {}).get("stable_s", 0.):
            self.observed[key] = observed
        if count >= max(1, math.ceil(seconds * HZ)):
            self.completed[key] = observed

    def observe(self, tick, state, clearance):
        if len(self.completed) == len(STEPS):
            return
        mode = next((number for number, (angle, _) in MODES.items()
                     if abs(state.knob_angle_deg - angle) <= 3.5), None)
        if state.output_on != self.was_on:
            if state.output_on:
                self.driven_mode = self.stopped_mode = None
                pressed_mode = mode
            else:
                self.stopped_mode = pressed_mode = self.driven_mode
                self.driven_mode = None
            self.press = (pressed_mode, state.output_on) if state.button_latched_pressed else None
        self.was_on = state.output_on
        if state.output_on and mode is not None:
            self.driven_mode = mode
        if state.output_on and self.press is not None and self.press[0] != mode:
            self.press = None

        evidence = dict(knob_deg=state.knob_angle_deg, frequency_hz=state.freq_hz,
                        voltage_vp=state.voltage_vp, output_on=state.output_on,
                        button_mm=state.button_pos_m * 1000,
                        peak_envelope_mm=state.max_envelope_amp_m * 1000,
                        visible_antinodes=state.visible_antinodes, node_to_peak=state.node_min_ratio,
                        envelope_stable=state.pattern_stable, driven_mode=self.driven_mode,
                        stopped_mode=self.stopped_mode)
        hand_clearance = None
        if ((state.output_on and mode and f"observe_m{mode}" not in self.completed)
                or (not state.output_on and self.stopped_mode == 2 and "ringdown" not in self.completed)):
            hand_clearance = clearance()
        clear = hand_clearance is not None and hand_clearance >= .30
        observed = dict(evidence, hand_string_clearance_mm=None if hand_clearance is None else hand_clearance * 1000)
        for number, (_, antinodes) in MODES.items():
            self._credit(f"dial_m{number}", mode == number and not state.output_on, .4, tick, evidence)
            for key, turning_on in (("enable", True), ("disable", False)):
                pressed = self.press == (number, turning_on)
                self._credit(f"{key}_m{number}", pressed and state.button_pos_m <= .0006, 0, tick,
                             dict(evidence, complete_press_seen=pressed))
            visible = (mode == number and state.output_on and clear
                       and abs(state.voltage_vp - 4.) <= .4 and state.visible_antinodes == antinodes
                       and state.max_envelope_amp_m >= .010 and state.node_min_ratio < .25
                       and state.pattern_stable)
            self._credit(f"observe_m{number}", visible, 1.8, tick, observed)
        if state.button_pos_m <= .0006:
            self.press = None
        still = (not state.output_on and self.stopped_mode == 2 and clear
                 and state.max_envelope_amp_m < .004 and state.visible_antinodes == 0)
        self._credit("ringdown", still, 0, tick, observed)

    def result(self):
        checks = {}
        for key in STEPS:
            passed = key in self.completed
            evidence = self.completed.get(key, self.observed.get(key, {}))
            checks[key] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress", "success": len(self.completed) == len(STEPS),
                "scoring_checks": checks}

