"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = (
    "load_a",
    "load_b",
    "close_lid",
    "start_preset",
    "open_after_unlock",
    "return_a",
    "return_b",
    "close_final_lid",
)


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


# The frozen dummy-tube demo reports these equipment interlocks.
DWELL_S = 0.25
DEMO_UNLOCK_S = 25


def valid_placement(row, radial_mm, speed_field="speed_mm_s"):
    return (
        isinstance(row, dict) and row.get("sealed") is True and row.get("held") is False
        and 0 <= number(row, "radial_error_mm") <= radial_mm
        and 0 <= number(row, "height_error_mm") <= 1
        and 0 <= number(row, "tilt_deg") <= 5
        and 0 <= number(row, speed_field) < 3
    )


def both_placed(row, radial_mm, speed_field="speed_mm_s"):
    mapped = row.get("placements")
    return isinstance(mapped, dict) and all(
        valid_placement(mapped.get(sample), radial_mm, speed_field) for sample in ("A", "B")
    )


def assess_dummy_tubes(checks):
    close = checks["close_lid"]
    row = close["evidence"]
    set_result(close, number(row, "stable_s") >= DWELL_S
               and abs(number(row, "lid_deg")) <= 2 and both_placed(row, 0.65))

    start = checks["start_preset"]
    row = start["evidence"]
    started_at = number(row, "sim_time_s")
    set_result(start, started_at >= 0 and row.get("physical_start_contact") is True
               and row.get("device_status") == "running" and abs(number(row, "lid_deg")) <= 2
               and both_placed(row, 0.65, "displacement_speed_mm_s"))

    def unlocked(row):
        return (start["passed"] and row.get("device_status") == "complete"
                and number(row, "sim_time_s") - started_at + 1e-9 >= DEMO_UNLOCK_S)

    opened = checks["open_after_unlock"]
    row = opened["evidence"]
    set_result(opened, unlocked(row) and number(row, "stable_s") >= DWELL_S
               and abs(number(row, "lid_deg")) >= 85)

    for prefix, radius in (("load", 0.65), ("return", 1)):
        for sample in ("A", "B"):
            check = checks[f"{prefix}_{sample.lower()}"]
            row = check["evidence"]
            appropriate_phase = row.get("device_status") == "ready" if prefix == "load" else unlocked(row)
            set_result(check, row.get("sample") == sample and valid_placement(row, radius)
                       and number(row, "stable_s") >= DWELL_S and abs(number(row, "lid_deg")) >= 85
                       and appropriate_phase)

    closed_again = checks["close_final_lid"]
    row = closed_again["evidence"]
    at = number(row, "sim_time_s")
    open_witness = any(
        checks[name]["passed"] and number(checks[name]["evidence"], "sim_time_s") < at
        for name in ("open_after_unlock", "return_a", "return_b")
    )
    set_result(closed_again, unlocked(row) and open_witness and number(row, "stable_s") >= DWELL_S
               and abs(number(row, "lid_deg")) <= 2 and both_placed(row, 1))


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "pcr_thermal_cycle" or type(raw.get("seed")) is not int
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
    assess_dummy_tubes(checks)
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
