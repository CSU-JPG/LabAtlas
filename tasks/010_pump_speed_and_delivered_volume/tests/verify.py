"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('position_a', 'set_low_speed', 'start_a', 'read_a', 'park_a', 'position_b', 'set_high_speed', 'start_b', 'compare_volume')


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


TICK_S = 1 / 120
DURATION_S = 20
RESERVOIR_ML = 300
SPILL_LIMIT_ML = 0.025
SPEED_BANDS_RPM = ((54, 66), (108, 132))
TIME_EPSILON_S = 1e-9
VOLUME_EPSILON_ML = 1e-9


def component(row, field, index):
    values = row.get(field)
    if isinstance(values, list) and len(values) == 2:
        value = values[index]
        if type(value) in (int, float) and abs(value) <= sys.float_info.max:
            return value
    return math.nan


def aligned(row, index):
    cylinders = row.get("cylinders_under_outlet")
    return isinstance(cylinders, list) and len(cylinders) == 2 and cylinders[index] is True


def run_record(row, index):
    run = row.get("run")
    low, high = SPEED_BANDS_RPM[index]
    if (
        isinstance(run, dict) and row.get("runs") == index + 1
        and low <= number(run, "setpoint_rpm") <= high
        and number(run, "start_s") >= 0
        and number(run, "key_depth_m") > 0.00066 and number(run, "key_force_n") > 0.06
    ):
        return run
    return None


def start_snapshot(row, index):
    run = run_record(row, index)
    if (run is not None and run.get("stop_s") is None and aligned(row, index)
            and 0 <= component(row, "cylinder_volumes_ml", index) < SPILL_LIMIT_ML
            and abs(number(row, "sim_time_s") - run["start_s"]) <= TICK_S + TIME_EPSILON_S):
        return run
    return None


def completed_reading(row, index, start_row):
    run = run_record(row, index)
    # A native reading dwell attests that all airborne water has landed.
    # Timestamps alone cannot certify that there are no parcels in flight.
    if (run is None or not aligned(row, index) or row.get("hands_clear") is not True
            or not (number(row, "stable_s") + TIME_EPSILON_S >= TICK_S
                    and 0 <= number(row, "rotor_rpm") <= 0.10)):
        return None
    t0 = run["start_s"]
    t1 = number(run, "stop_s")
    span = t1 - t0
    when = number(row, "sim_time_s")
    released, spinning, exited, arrived, last = (number(run, key) for key in (
        "key_released_s", "first_rotor_s", "first_exit_s", "first_arrival_s", "last_arrival_s",
    ))
    delivered = component(run, "volume_ml", index)
    initial_content = component(row, "cylinder_volumes_ml", index) - delivered
    started = start_snapshot(start_row, index)
    spill = number(row, "spill_ml")
    if started is not None and abs(started["start_s"] - t0) <= TIME_EPSILON_S:
        before = number(start_row, "spill_ml")
        if before >= 0:
            spill -= before
    if not (
        abs(span - DURATION_S) < 2 * TICK_S - TIME_EPSILON_S
        and component(run, "collection_s", index) + TIME_EPSILON_S >= span - 2 * TICK_S
        and t0 < spinning < exited < arrived <= last <= when + TIME_EPSILON_S
        and t0 < released <= when + TIME_EPSILON_S and t1 <= when + TIME_EPSILON_S
        and 0 < delivered <= RESERVOIR_ML and -VOLUME_EPSILON_ML <= initial_content < SPILL_LIMIT_ML
        and 0 <= spill < SPILL_LIMIT_ML
    ):
        return None
    return {
        "start_s": t0, "end_s": max(t1, last), "duration_s": span,
        "rpm": run["setpoint_rpm"], "volume_ml": delivered, "spill_ml": spill,
    }


def assess_pump_runs(checks):
    readings = []
    for index, (start_key, read_key) in enumerate((("start_a", "read_a"), ("start_b", "compare_volume"))):
        start = checks[start_key]
        start_row = start["evidence"]
        set_result(start, start_snapshot(start_row, index) is not None)
        check = checks[read_key]
        row = check["evidence"]
        reading = completed_reading(row, index, start_row)
        set_result(check, reading is not None)
        if reading is not None:
            row["settled_reading"] = reading
        readings.append(reading)

    # The last point certifies the B run and reading. A comparison is a
    # separate result and uses the two measured run deliveries.
    a, b = readings
    row = checks["compare_volume"]["evidence"]
    row.pop("run_volumes_ml", None)
    row.pop("volume_difference_ml", None)
    row["reading_status"] = row["status"]
    row["comparison"] = {"status": "blocked"}
    if a is None or b is None:
        return
    if a["end_s"] >= b["start_s"]:
        row["comparison"] = {"status": "failed", "reason": "Run windows are not separate and ordered"}
        return
    row["run_volumes_ml"] = [a["volume_ml"], b["volume_ml"]]
    row["volume_difference_ml"] = b["volume_ml"] - a["volume_ml"]
    row["comparison"] = {
        "status": "passed",
        "flow_rates_ml_min": [60 * run["volume_ml"] / run["duration_s"] for run in readings],
    }


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "peristaltic_pump" or type(raw.get("seed")) is not int
            or raw.get("seed") != 87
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
    assess_pump_runs(checks)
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
