"""Derive validator phase boundaries from live trusted physical state.

No expert controller, trajectories, or archived results are used. Opening a
gripper is only a transition hint after a measured held-rest release pose. The
underlying validator measures clearance, contact, crossings and pendulum
length for the corresponding steps.
"""

import math

from benchmark_score import EXPERT_ONLY_TRIAL_CHECKS, LENGTH_CHECKS, SETTLE_CHECKS, completed_preparation, reel_turn_checks


class PhaseDriver:
    def __init__(self, validator):
        self.validator = validator
        self.row = None
        self.turn = None
        self.preparations = [None, None]

    def before_gripper_opening(self, driver, opening_sides):
        judge, row = self.validator, self.row
        prefix, _, phase = judge.mode.partition("_")
        if row is None or prefix not in ("short", "long"):
            return
        holding = row["bob_grasping_hands"]
        if not holding or not opening_sides.issuperset(holding):
            return
        group = 0 if prefix == "short" else 1
        if phase == "preparation":
            hold = judge.trials[group]["hold"]
            if hold is not None and hold["step"] == row["step"]:
                judge.begin_release(group, driver)
        elif phase in ("opening", "free"):
            state = row["mechanism"]
            if (row["bob_continuous_grasp_s"] + 1e-12 >= judge.MIN_BILATERAL_S
                    and abs(abs(state["angle_deg"]) - judge.ANGLE_DEG) <= judge.ANGLE_TOL_DEG
                    and judge.allows_length_error(abs(state["length_m"] - judge.lengths[group]), judge.lengths[group])
                    and all(judge._release_rest_checks(state).values())):
                previous = completed_preparation(judge._trial_result(group))
                if previous is not None:
                    self.preparations[group] = previous
                judge.begin_release(group, driver, retry=True)

    def observe_step(self, driver):
        judge = self.validator
        self.row = judge.sample(driver)
        prefix, _, phase = judge.mode.partition("_")
        if prefix in ("short", "long") and phase in ("opening", "free"):
            group = 0 if prefix == "short" else 1
            if judge.trials[group]["closed_s"] is None and judge.ready(group):
                judge.close_measurement(group, driver, retry_invalid=True, ignored_checks=EXPERT_ONLY_TRIAL_CHECKS)
        elif judge.mode == "capture" and self._captured():
            judge.begin_adjustment(driver, require_vertical=False, wait_for_rotation=True)
        elif judge.mode == "adjusting":
            self._check_reel(driver)

    def _check_reel(self, driver):
        judge, row = self.validator, self.row
        if not judge.allows_length_error(abs(row["mechanism"]["length_m"] - judge.lengths[1]), judge.lengths[1]):
            return
        clear = row["time_s"] - judge._touch.get(("drum", "any"), -math.inf) >= judge.STABILITY_WINDOW_S
        if self.turn is not None and not clear:
            return
        checks, measurements = judge._adjustment_end_checks(row)
        turn_checks = reel_turn_checks(checks, measurements)
        if self.turn is None and all(turn_checks.values()):
            self.turn = {"time_s": row["time_s"], "checks": turn_checks, "measurements": measurements}
        required = (*LENGTH_CHECKS, *SETTLE_CHECKS)
        if self.turn is not None and clear and all(checks[name] for name in required):
            judge.end_adjustment(driver, required_checks=required)

    def _captured(self):
        judge, row = self.validator, self.row
        capture, state = judge.capture, row["mechanism"]
        return bool(
            capture and capture["first_bilateral_contact"] is not None
            and row["bob_continuous_grasp_s"] + 1e-12 >= judge.MIN_BILATERAL_S
            and row["bob_bilateral_recent"]
            and judge.allows_length_error(abs(state["length_m"] - judge.lengths[0]), judge.lengths[0])
            and all(judge._rest_checks(state).values())
        )

