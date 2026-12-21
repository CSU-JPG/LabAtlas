"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('open_for_water', 'lift_water', 'seat_water', 'close_with_water', 'press_zero', 'read_water_blank', 'reopen_for_exchange', 'return_water', 'lift_sucrose', 'seat_sucrose', 'close_with_sucrose', 'start_measurement', 'read_sucrose')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


def number(row, field):
    value = row.get(field)
    if type(value) in (int, float) and abs(value) <= sys.float_info.max:
        return value
    return math.nan


def set_result(check, qualified):
    if qualified or check["passed"]:
        check["passed"] = bool(qualified)
        check["evidence"]["status"] = "passed" if qualified else "failed"


def seated(row, sample, location="chamber"):
    samples = row.get("samples")
    return isinstance(samples, dict) and samples.get(sample) == location


def released(row, sample):
    forces = row.get("hand_force_n")
    return isinstance(forces, dict) and 0 <= number(forces, sample) < 0.04


def lid_closed(row, sample):
    return seated(row, sample) and abs(number(row, "lid_angle_deg")) <= 2


def recorded_events(row, *names):
    events = row.get("optical_events")
    return isinstance(events, list) and all(name in events for name in names)


def assess_optical_readings(checks):
    # The native seat labels already encode the calibrated position and both
    # orientation limits. A parked water tube is irrelevant to the sucrose seat.
    seat = checks["seat_sucrose"]
    row = seat["evidence"]
    set_result(seat, number(row, "lid_angle_deg") >= 136
               and seated(row, "Sucrose") and released(row, "Sucrose"))

    close = checks["close_with_sucrose"]
    row = close["evidence"]
    set_result(close, lid_closed(row, "Sucrose") and number(row, "stable_s") >= 0.12)

    start = checks["start_measurement"]
    start_row = start["evidence"]
    started = lid_closed(start_row, "Sucrose") and recorded_events(start_row, "measure_start")
    set_result(start, started and number(start_row, "stable_s") >= 0.06)

    # The process emits the result event only after an uninterrupted window
    # with the correct sample seated and the lid closed. The read step also
    # preserves the wait with the fingertips clear of the display.
    sucrose = checks["read_sucrose"]
    row = sucrose["evidence"]
    display = number(row, "sucrose_deg")
    set_result(sucrose, lid_closed(row, "Sucrose") and math.isfinite(display)
               and recorded_events(row, "measure_start", "sucrose_recorded")
               and number(row, "screen_hand_clearance_m") >= 0.035
               and number(row, "stable_s") >= 0.30)
    row["reading_status"] = row["status"]

    blank = checks["read_water_blank"]
    water = blank["evidence"]
    water_deg = number(water, "water_deg")
    set_result(blank, lid_closed(water, "Water") and recorded_events(water, "zero_start", "water_zeroed")
               and abs(water_deg) <= 0.05 and number(water, "stable_s") >= 0.14)

    row.pop("difference_deg", None)
    row["blank_correction"] = {"status": "blocked"}
    if (sucrose["passed"] and blank["passed"] and started
            and 0 <= number(water, "sim_time_s") < number(start_row, "sim_time_s") < number(row, "sim_time_s")
            and number(row, "water_deg") == water_deg):
        # sucrose_deg is the instrument display. The simulator has already
        # applied its zero to this value, so the same blank is not deducted twice.
        row["difference_deg"] = display
        row["blank_correction"] = {"status": "passed", "water_blank_deg": water_deg,
                                   "corrected_rotation_deg": display}


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "polarimeter_water_sucrose" or type(raw.get("seed")) is not int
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
    # Missing historical observations remain blocked. A later measured
    # operation can pass when an unrelated earlier operation did not.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_optical_readings(checks)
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
