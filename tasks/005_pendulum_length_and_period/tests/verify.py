"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('hold_short_at_rest', 'release_short_and_withdraw', 'measure_short_period', 'recapture_and_brake', 'turn_reel_while_supporting', 'release_reel_and_stabilize', 'hold_long_at_rest', 'release_long_and_withdraw', 'measure_long_period')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


def number(row, key):
    value = row.get(key)
    if type(value) in (int, float) and abs(value) <= sys.float_info.max:
        return value
    return math.nan


def set_result(check, qualified):
    if qualified or check["passed"]:
        check["passed"] = bool(qualified)
        check["evidence"]["status"] = "passed" if qualified else "failed"


HOLD_FLAGS = ("measured_rest_pose", "same_bob_grasped_with_both_fingers", "actual_held_motion_reached_30deg")
RELEASE_FLAGS = (
    "opening_registered", "measured_stationary_hold_precedes_opening",
    "opening_3d_inclination_within_tolerance", "opening_actual_COM_length_matches_group",
    "opening_translation_nearly_stationary", "opening_orbital_motion_nearly_stationary",
    "opening_orbital_amplitude_matches_30deg", "hands_clear_full_sweep_before_timing",
)
MEASUREMENT_FLAGS = (
    "eleven_same_direction_crossings_for_ten_periods", "independently_closed_measurement_window",
    "no_bob_contact_during_this_free_window", "actual_free_COM_length_within_tolerance",
    "COM_length_drift_within_tolerance", "actual_release_plane_excursion_within_tolerance",
    "period_error_within_tolerance", "period_cv_within_tolerance",
    "same_phase_energy_growth_within_tolerance", "same_phase_energy_span_within_tolerance",
    "free_orbital_amplitude_within_tolerance",
)


def measured(row, required, ignored=()):
    facts = row.get("checks")
    return (
        isinstance(facts, dict) and all(facts.get(name) is True for name in required)
        and all(flag is True for name, flag in facts.items() if name not in ignored)
    )


def length_matches(value, nominal):
    return abs(value - nominal) <= 0.10 * nominal + 1e-12


def assess_group(checks, label, nominal):
    hold = checks[f"hold_{label}_at_rest"]
    release = checks[f"release_{label}_and_withdraw"]
    period = checks[f"measure_{label}_period"]
    rest, opened, window = (entry["evidence"] for entry in (hold, release, period))
    held_at = number(rest, "time_s")
    pose = rest.get("pose")
    set_result(hold, held_at >= 0 and measured(rest, HOLD_FLAGS)
               and isinstance(pose, dict) and length_matches(number(pose, "length_m"), nominal))
    open_at = number(opened, "opening_time_s")
    clear_at = number(opened, "time_s")
    set_result(release, hold["passed"] and 0 <= held_at <= open_at <= clear_at
               and number(opened, "minimum_clearance_m") >= 0.020
               and measured(opened, RELEASE_FLAGS, ignored=("matched_actual_release_angles",)))

    # If an invalid retry replaced the measurement, the native exporter can
    # retain an older hold/release pair. A false same-release marker cannot be
    # ignored unless the exported current release itself failed only the
    # cross-length angle comparison.
    flags = window.get("checks")
    release_matches = isinstance(flags, dict) and (
        flags.get("valid_release_for_this_measurement") is True
        or (label == "long" and release["passed"]
            and opened["checks"].get("matched_actual_release_angles") is False
            and flags.get("valid_release_for_this_measurement") is False)
    )
    period_s = number(window, "period_s")
    closed_at = number(window, "time_s")
    set_result(period, bool(
        release["passed"] and release_matches and 0 < period_s
        and closed_at - clear_at + 1e-9 >= 10 * period_s
        and number(window, "nominal_length_m") == nominal
        and length_matches(number(window, "actual_mean_length_m"), nominal)
        and window.get("same_direction_crossings") == 11
        and 0 <= number(window, "period_relative_error") <= 0.1
        and 0 <= number(window, "period_cv") <= 0.1
        and measured(window, MEASUREMENT_FLAGS,
                     ignored=("valid_release_for_this_measurement", "finished_after_second_measurement"))
    ))


def assess_adjustment(checks):
    captured = checks["recapture_and_brake"]
    row = captured["evidence"]
    capture_at = number(row, "time_s")
    # The capture is a physical event in its own right. Timing or release
    # errors in the short period measurement do not invalidate a real catch.
    set_result(captured, capture_at >= 0
               and measured(row, ("captured_with_two_real_fingers", "capture_contact_at_least_50ms",
                                  "recaptured_and_braked", "actual_short_length")))

    turned = checks["turn_reel_while_supporting"]
    row = turned["evidence"]
    turn_at = number(row, "time_s")
    set_result(turned, captured["passed"] and 0 <= capture_at <= number(row, "reel_motion_started_s") <= turn_at
               and length_matches(number(row, "actual_length_m"), 0.5)
               and 0 < number(row, "delta_actual_length_m")
               and 0.9 <= number(row, "hold_coverage_fraction") <= 1
               and measured(row, ("joint_and_body_rotation_agree", "actual_long_length",
                                  "ball_continuously_held", "ball_still_held",
                                  "wheel_paid_out_with_finger_contact")))

    stable = checks["release_reel_and_stabilize"]
    row = stable["evidence"]
    set_result(stable, turned["passed"] and turn_at <= number(row, "time_s")
               and measured(row, ("wheel_hand_released_for_stability_window", "actual_length_stable_after_wheel_release",
                                  "actual_wheel_position_stable", "completed_supported_adjustment")))


def assess_pendulum(checks):
    assess_group(checks, "short", 0.3)
    assess_adjustment(checks)
    assess_group(checks, "long", 0.5)
    short, long = (checks[name] for name in ("measure_short_period", "measure_long_period"))
    comparison = {"status": "blocked"}
    if short["passed"] and long["passed"]:
        short_open, long_open = (
            checks[f"release_{label}_and_withdraw"]["evidence"].get("opening")
            for label in ("short", "long")
        )
        if isinstance(short_open, dict) and isinstance(long_open, dict):
            angle_diff = abs(number(short_open, "angle_deg") - number(long_open, "angle_deg"))
            first, second = (entry["evidence"]["period_s"] for entry in (short, long))
            if math.isfinite(angle_diff):
                comparison = {"status": "failed", "release_angle_difference_deg": angle_diff}
                if angle_diff <= 3 and second > first:
                    comparison.update(status="passed", short_period_s=first, long_period_s=second,
                                      period_ratio_long_over_short=second / first)
    long["evidence"]["comparison"] = comparison


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "pendulum_length_period" or type(raw.get("seed")) is not int
            or raw.get("seed") != 42
            or raw.get("termination_reason") not in {"finished", "wall_clock", "steps"}):
        raise ValueError("Unscorable task identity or termination")
    verdict = raw.get("evaluation")
    if not isinstance(verdict, dict) or type(verdict.get("success")) is not bool:
        raise ValueError("Malformed verdict")
    checks = verdict.get("scoring_checks")
    if not isinstance(checks, dict):
        raise ValueError("Wrong scoring contract")
    if tuple(checks) != STEP_CRITERIA:
        raise ValueError("Wrong scoring contract")
    if any(not isinstance(entry, dict) or type(entry.get("passed")) is not bool
           or not isinstance(entry.get("evidence"), dict) for entry in checks.values()):
        raise ValueError("Invalid check evidence")
    # Historical results use "blocked" for unmeasured or ordered-out steps.
    # Evaluate each physical outcome from its own archived evidence.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_pendulum(checks)
    passed_steps = sum(entry["passed"] for entry in checks.values())
    return passed_steps / len(STEP_CRITERIA), checks


def main(source, target):
    try:
        score, checks = assess(source)
    except (ValueError, OSError) as exc:
        # No numeric score for missing, malformed or infrastructure results.
        (target / "infrastructure_error.json").write_text(
            json.dumps({"infrastructure_error": str(exc)}) + "\n", encoding="utf-8")
        return 1
    (target / "reward.json").write_text(json.dumps({"reward": score}) + "\n", encoding="utf-8")
    (target / "reward.txt").write_text(f"{score}\n", encoding="utf-8")
    (target / "scoring_evidence.json").write_text(json.dumps(checks) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
