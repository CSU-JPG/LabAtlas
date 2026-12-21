"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('mark_initial', 'mark_unwound', 'release_wheel', 'observe_bottom', 'observe_rebound', 'restore_upper', 'restore_lower', 'withdraw_hands')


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


# The frozen instrument spec defines the fully unwound mark and cursor travel.
WOUND_M = 0.822
UNWOUND_M = 0.145
CURSOR_HOME_M = (WOUND_M - 0.026, UNWOUND_M + 0.026)
MARK_TOLERANCE_M = 0.003


def component(row, key, index):
    values = row.get(key)
    if isinstance(values, list) and len(values) > index:
        value = values[index]
        if type(value) in (int, float) and abs(value) <= sys.float_info.max:
            return value
    return math.nan


def correct_mark(row, index):
    target = number(row, "axle_height_m") if index == 0 else UNWOUND_M
    return abs(component(row, "marker_heights_m", index) - target) < MARK_TOLERANCE_M


def cursor_home(row, index):
    return abs(component(row, "marker_heights_m", index) - CURSOR_HOME_M[index]) < MARK_TOLERANCE_M


def assess_cursors(checks):
    rows = [(key, step["evidence"].copy()) for key, step in checks.items()
            if number(step["evidence"], "sim_time_s") >= 0]
    for i, name in enumerate(("mark_initial", "mark_unwound")):
        check = checks[name]
        row = check["evidence"]
        set_result(check, check["passed"] and correct_mark(row, i)
                   and number(row, "pin_retraction_m") < 0.010)
        if not check["passed"]:
            for source, sample in rows:
                if (source in ("mark_initial", "mark_unwound")
                        and abs(number(sample, "axle_height_m") - WOUND_M) <= MARK_TOLERANCE_M
                        and correct_mark(sample, i) and number(sample, "pin_retraction_m") < 0.010
                        and component(sample, "hand_forces_n", i) >= 0.15):
                    check.update(passed=True, evidence={**sample, "status": "passed", "observed_in": source})
                    break

    withdrawn = checks["withdraw_hands"]
    terminal = withdrawn["evidence"]
    set_result(withdrawn, withdrawn["passed"] and number(terminal, "stable_s") + 1e-9 >= 0.12
               and number(terminal, "hand_clearance_m") > 0.008
               and all(cursor_home(terminal, i) for i in (0, 1))
               and all(0 <= component(terminal, "hand_forces_n", i) < 0.03 for i in range(3)))
    for i, name in enumerate(("restore_upper", "restore_lower")):
        check = checks[name]
        row = check["evidence"]
        source = name
        if not check["passed"] and withdrawn["passed"]:
            row, source = terminal, "withdraw_hands"
        at = number(row, "sim_time_s")
        # The native restore event attests cursor motion and released speed.
        # An earlier measured position outside home excludes credit at rest.
        moved = any(
            number(sample, "sim_time_s") < at
            and abs(component(sample, "marker_heights_m", i) - CURSOR_HOME_M[i]) >= MARK_TOLERANCE_M
            for _, sample in rows
        )
        qualified = (moved and cursor_home(row, i)
                     and 0 <= component(row, "hand_forces_n", i) < 0.03)
        if qualified and source != name:
            check.update(passed=True, evidence={**row, "status": "passed", "observed_in": source})
        else:
            set_result(check, check["passed"] and qualified)


def turning_point(value):
    if isinstance(value, list) and len(value) == 3 and all(
        type(x) in (int, float) and abs(x) <= sys.float_info.max for x in value
    ):
        return tuple(value)
    return None


def valid_bottom(point, released_at):
    return point is not None and 0 <= released_at < point[0] and point[1] < UNWOUND_M + 0.019 and abs(point[2]) > 5


def assess_flight(checks):
    release = checks["release_wheel"]
    sent = release["evidence"]
    released_at = number(sent, "sim_time_s")
    set_result(release, release["passed"] and released_at >= 0
               and number(sent, "pin_retraction_m") >= 0.010
               and 0 <= number(sent, "wheel_hand_force_n") <= 0.10)
    if not release["passed"]:
        released_at = math.nan
    bottom = checks["observe_bottom"]
    observed_bottom = bottom["passed"]
    low = bottom["evidence"]
    point = (number(low, "sim_time_s"), number(low, "axle_height_m"), number(low, "spin_rad_s"))
    set_result(bottom, bottom["passed"] and valid_bottom(point, released_at)
               and number(low, "axle_vertical_speed_m_s") >= 0 and low.get("flight_interrupted") is False)

    rebound = checks["observe_rebound"]
    high = rebound["evidence"]
    same_low, peak = (turning_point(high.get(name)) for name in ("first_bottom", "first_rebound"))
    set_result(rebound, bool(
        rebound["passed"] and valid_bottom(same_low, released_at)
        and (not observed_bottom or (bottom["passed"] and same_low == point))
        and peak is not None and peak[0] - same_low[0] + 1e-9 >= 0.60
        and peak[0] < number(high, "sim_time_s") and peak[1] > UNWOUND_M + 0.120
        and peak[1] - number(high, "axle_height_m") > 0.0025
        and number(high, "stable_s") + 1e-9 >= 0.40
        and number(high, "spin_rad_s") > 0 and high.get("flight_interrupted") is False
    ))
    high["comparison"] = {"status": "blocked"}
    start = checks["mark_initial"]["evidence"]
    axle = number(start, "axle_height_m")
    if (rebound["passed"] and 0 <= number(start, "sim_time_s") < released_at
            and abs(component(sent, "marker_heights_m", 0) - axle) < MARK_TOLERANCE_M
            and abs(component(sent, "marker_heights_m", 1) - UNWOUND_M) < MARK_TOLERANCE_M):
        high["comparison"] = {
            "status": "passed", "start_height_m": axle, "bottom_height_m": same_low[1],
            "rebound_height_m": peak[1], "rebound_below_start_m": axle - peak[1],
        }


def assess_wheel(checks):
    assess_cursors(checks)
    assess_flight(checks)


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "maxwell_wheel" or type(raw.get("seed")) is not int
            or raw.get("seed") != 85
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
    assess_wheel(checks)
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
