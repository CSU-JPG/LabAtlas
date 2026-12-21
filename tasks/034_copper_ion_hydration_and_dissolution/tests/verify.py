"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('copper_added', 'sand_added', 'copper_water', 'sand_water', 'compared')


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


TUBES = ("S1", "S2")


def amount(row, field, tube):
    values = row.get(field)
    return number(values, tube) if isinstance(values, dict) else float("nan")


def uncontaminated_record(row):
    # This archive records the maximum cross-transfer across the two tubes.
    # When either limit is exceeded it cannot identify the affected tube.
    return (
        0 <= number(row, "cross_solid_g") <= 0.012
        and 0 <= number(row, "cross_water_ml") <= 0.4
        and row.get("tubes_displaced") is False
    )


def dry_dose(row, tube):
    water = amount(row, "water_ml", tube)
    return (
        0.108 <= amount(row, "dry_g", tube) <= 0.132
        and water >= 0 and water + number(row, "cross_water_ml") < 0.05
    )


def wet_outcome(row, tube):
    if not 7.2 <= amount(row, "water_ml", tube) <= 8.8 or not amount(row, "dry_g", tube) > 0:
        return False
    if tube == "S1":
        return 0.95 <= amount(row, "dissolved_fraction", tube) <= 1
    return amount(row, "remaining_solid_g", tube) >= 0.108


def assess_samples(checks):
    # Each snapshot contains both tubes' inventories. It can support another
    # tube's result, even if the old ordered scorer had not reached that tube.
    rows = [(key, entry["evidence"].copy()) for key, entry in checks.items()
            if number(entry["evidence"], "time_s") >= 0
            and uncontaminated_record(entry["evidence"])]
    for tube, sample in zip(TUBES, ("copper", "sand")):
        for suffix, predicate in (("added", dry_dose), ("water", wet_outcome)):
            check = checks[f"{sample}_{suffix}"]
            if check["passed"]:
                continue
            witness = next(((step, row) for step, row in rows if predicate(row, tube)), None)
            if witness is not None:
                step, row = witness
                check.update(passed=True, evidence={**row, "status": "passed", "observed_in": step})

    final = checks["compared"]
    end = final["evidence"]
    end_at = number(end, "time_s")
    dry = next((row for _, row in rows
                if number(row, "dry_comparison_s") >= 1.5 and row["time_s"] < end_at
                and all(dry_dose(row, tube) for tube in TUBES)), None)
    end["dry_control"] = {"status": "blocked"} if dry is None else {
        "status": "passed", "time_s": dry["time_s"], "duration_s": dry["dry_comparison_s"],
    }
    if final["passed"] and not (
        dry is not None and uncontaminated_record(end)
        and number(end, "final_comparison_s") >= 2.5
        and end_at - dry["time_s"] >= 2.5
        and all(wet_outcome(end, tube) for tube in TUBES)
    ):
        final["passed"] = False
        end.update(status="failed", dependency_error="Comparison needs a dry control and both valid wet outcomes")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "copper_aqua_complex" or type(raw.get("seed")) is not int
            or raw.get("seed") != 98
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
    policy = verdict.get("scoring_policy", "ordered_progress")
    if policy not in {"ordered_progress", "independent_progress"}:
        raise ValueError("Wrong scoring policy")
    for entry in checks.values():
        expected = "passed" if entry["passed"] else "failed"
        status = entry["evidence"].get("status")
        if policy == "independent_progress" and status != expected:
            raise ValueError("Step status disagrees with the independent verdict")
        if policy == "ordered_progress":
            allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
            if status not in allowed:
                raise ValueError("Step status disagrees with the ordered verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_samples(checks)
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
