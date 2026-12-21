"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('dose_alum', 'return_dose_cup', 'seat_test_jar', 'lower_paddle', 'start_mixer', 'rapid_stir', 'slow_stir', 'stop_mixer', 'settle_jars', 'park_first_paddle', 'park_second_paddle', 'set_backlight', 'observe_flocs')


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


RELATIVE_ERROR_TOLERANCE = 0.10


def close_to_target(value, target):
    return abs(value - target) <= target * RELATIVE_ERROR_TOLERANCE + 1e-9


def pair_in(row, field, lower, upper):
    values = row.get(field)
    return isinstance(values, list) and len(values) == 2 and all(
        type(value) in (int, float) and lower <= value < upper for value in values
    )


def parked(row, minimum):
    stations = row.get("released_parked_stations")
    return (
        isinstance(stations, list) and len(stations) >= minimum
        and all(type(i) is int and i in (3, 4) for i in stations)
        and len(set(stations)) >= minimum
    )


def restore_observed(checks, rows, step, predicate):
    check = checks[step]
    if check["passed"]:
        return
    witness = next(((name, row) for name, row in rows if predicate(row)), None)
    if witness is not None:
        name, row = witness
        check.update(passed=True, evidence={**row, "status": "passed", "observed_in": name})


def confirm_jar_treatment(checks):
    rows = [(step, check["evidence"].copy()) for step, check in checks.items()
            if number(check["evidence"], "sim_time_s") >= 0]
    restore_observed(checks, rows, "seat_test_jar",
                     lambda row: pair_in(row, "jar_center_errors_mm", 0, 4))
    restore_observed(checks, rows, "rapid_stir",
                     lambda row: row.get("speed_change_requested", 0 < number(row, "speed_setpoint_rpm") < 120)
                     is True and close_to_target(number(row, "rapid_s"), 5))
    # The simulator accumulates the longest continuous interval with both
    # shafts in the slow-speed band. It records this even after a bad fast stage.
    restore_observed(checks, rows, "slow_stir",
                     lambda row: close_to_target(number(row, "speed_setpoint_rpm"), 30)
                     and close_to_target(number(row, "slow_s"), 10))
    restore_observed(checks, rows, "stop_mixer",
                     lambda row: number(row, "quiet_settling_s") > 0
                     and pair_in(row, "measured_rpm", 0, 0.30))
    for step, minimum in (("park_first_paddle", 1), ("park_second_paddle", 2)):
        restore_observed(checks, rows, step, lambda row: parked(row, minimum))
    restore_observed(checks, rows, "set_backlight",
                     lambda row: row.get("lamp") is True
                     and row.get("paddles_latched", parked(row, 2)) is True)

    final = checks["observe_flocs"]
    if not final["passed"]:
        return
    row = final["evidence"]
    dose = row.get("dose_ml")
    # Judge comparability at the observation. A missed cup return or fast
    # timer does not change preparation, seating, or the measured outcome.
    if not (
        isinstance(dose, list) and len(dose) == 2
        and all(type(value) in (int, float) for value in dose)
        and close_to_target(dose[0], 2) and dose[1] == 0
        and pair_in(row, "jar_center_errors_mm", 0, 4)
        and pair_in(row, "measured_rpm", 0, 0.30)
        and pair_in(row, "paddle_lift_m", 0.068, sys.float_info.max)
        and number(row, "quiet_settling_s") + 1e-9 >= 5
        and row.get("lamp") is True and row.get("hands_clear") is True
        and number(row, "stable_s") >= 0.25
        and 0 <= number(row, "control_deposit_mm") < number(row, "treated_deposit_mm")
        and 0 <= number(row, "control_clarity") < number(row, "treated_clarity") <= 1
    ):
        final["passed"] = False
        row.update(status="failed", dependency_error="No comparable treated and control jar observations")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "jar_test_floc_settling" or type(raw.get("seed")) is not int
            or raw.get("seed") != 71
            or raw.get("termination_reason") not in {"finished", "wall_clock", "steps"}):
        raise ValueError("Unscorable task identity or termination")
    verdict = raw.get("evaluation")
    if not isinstance(verdict, dict) or type(verdict.get("success")) is not bool:
        raise ValueError("Malformed verdict")
    checks = verdict.get("scoring_checks")
    if not isinstance(checks, dict):
        raise ValueError("Wrong scoring contract")
    aliases = {"park_left_paddle": "park_first_paddle", "park_right_paddle": "park_second_paddle"}
    checks = {aliases[key] if key in aliases and aliases[key] not in checks else key: value
              for key, value in checks.items()}
    if tuple(checks) != STEP_CRITERIA:
        raise ValueError("Wrong scoring contract")
    if any(not isinstance(entry, dict) or type(entry.get("passed")) is not bool
           or not isinstance(entry.get("evidence"), dict) for entry in checks.values()):
        raise ValueError("Invalid check evidence")
    # Historical observations may be blocked. A measured later criterion
    # can count even when an unrelated earlier criterion did not pass.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    confirm_jar_treatment(checks)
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
