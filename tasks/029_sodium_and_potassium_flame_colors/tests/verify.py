"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('pick_up', 'baseline', 'sodium', 'clean', 'potassium', 'return')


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
    return float("nan")


def assess_potassium(check):
    if not check["passed"]:
        return
    evidence = check["evidence"]
    dip = evidence.get("potassium_dip")
    flame = evidence.get("potassium_flame")
    rays = flame.get("through_cobalt") if isinstance(flame, dict) else None
    if (
        isinstance(dip, dict) and isinstance(flame, dict) and isinstance(rays, dict)
        and dip.get("liquid") == "potassium" and number(dip, "dwell_s") >= 0.28
        and 0 <= number(dip, "time_s") < number(flame, "time_s")
        and number(flame, "dwell_s") >= 1.45 and number(flame, "normalized_heat") >= 0.74
        and rays.get("loop_ray_hits_plate") is True and number(rays, "clear_rays") >= 4
        and number(rays, "minimum_edge_m") > 0.004
        and flame.get("observed_band") == "potassium_violet"
        and number(flame, "k_emission") > 0.11
        and 0 <= number(flame, "sodium_load") < 0.025
    ):
        return
    check["passed"] = False
    evidence.update(status="failed", dependency_error="No valid potassium observation with low sodium load")


def assess_return(checks):
    returned = checks["return"]
    if not returned["passed"]:
        return
    reading = returned["evidence"].get("return")
    at = number(reading, "time_s") if isinstance(reading, dict) else float("nan")
    # A real return needs earlier evidence of the loop outside its rack. A
    # partial dip or flame observation can establish that without a point.
    prior_off_rack_time = number(reading, "prior_off_rack_time_s")
    away = 0 <= prior_off_rack_time < at or any(
        isinstance(sample, dict) and number(sample, "wire_seat_error_m") >= 0.003
        and sample.get("rack_supported") is False and 0 <= number(sample, "time_s") < at
        for key, row in checks.items() if key != "return"
        for sample in row["evidence"].values()
    )
    if away and number(reading, "dwell_s") >= 0.55 and reading.get("rack_supported") is True:
        return
    returned["passed"] = False
    returned["evidence"].update(status="failed", dependency_error="No sustained rack return after the loop was off rack")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "flame_test" or type(raw.get("seed")) is not int
            or raw.get("seed") != 105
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
    # A trusted observation can count after an unrelated criterion fails.
    # Historical results still use "blocked" where no observation was made.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_potassium(checks["potassium"])
    assess_return(checks)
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
