"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('position_receiver', 'fill_vessels', 'return_pour_beaker', 'observe_upper', 'open_stopcock', 'close_stopcock', 'observe_lower')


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


MAX_SPILL_ML = 0.75
LEVEL_SPREAD_MM = 1.0


def level_set(evidence, *, after_drain):
    heights = evidence.get("height_above_manifold_mm")
    received = number(evidence, "receiver_ml")
    closed = (number(evidence, "valve_aperture_m2") == 0
              if "valve_aperture_m2" in evidence else abs(number(evidence, "valve_deg")) <= 3)
    if (
        isinstance(heights, list) and len(heights) == 4
        and all(type(x) in (int, float) and 0 <= x <= sys.float_info.max for x in heights)
        and max(heights) - min(heights) <= LEVEL_SPREAD_MM
        and number(evidence, "stable_s") >= 2.0
        and 0 <= number(evidence, "rate_mm_s") <= 0.35
        and closed
        and number(evidence, "added_ml") > 0
        and (received > 0 if after_drain else received == 0)
        and evidence.get("hands_clear") is True and evidence.get("receiver_under_outlet") is True
    ):
        return heights
    return None


def assess_levels(checks):
    upper, lower = (checks[f"observe_{position}"] for position in ("upper", "lower"))
    before = level_set(upper["evidence"], after_drain=False)
    after = level_set(lower["evidence"], after_drain=True)
    for check, heights in ((upper, before), (lower, after)):
        # A qualified continuous level record supports an observation even when
        # its old verdict also included spill or a comparison with another set.
        if heights is not None:
            check["passed"] = True
            check["evidence"]["status"] = "passed"
        elif check["passed"]:
            check["passed"] = False
            check["evidence"].update(status="failed", dependency_error="No stable level reading")
    before_at = number(upper["evidence"], "sim_time_s")
    after_at = number(lower["evidence"], "sim_time_s")
    comparison = {"status": "blocked"}
    if before is not None and after is not None and 0 <= before_at < after_at:
        fell = max(after) < min(before)
        comparison = {
            "status": "passed" if fell else "failed",
            "all_lower": fell,
            "drop_by_branch_mm": [a - b for a, b in zip(before, after)],
            "upper_spread_mm": max(before) - min(before),
            "lower_spread_mm": max(after) - min(after),
        }
    lower["evidence"]["reading_status"] = lower["evidence"]["status"]
    lower["evidence"]["comparison"] = comparison
    if lower["passed"] and comparison["status"] != "passed":
        lower["passed"] = False
        lower["evidence"]["status"] = "failed"


def assess_transfer_spill(checks):
    pour, drain = (checks[key] for key in ("fill_vessels", "open_stopcock"))
    pour_spill = number(pour["evidence"], "pour_spill_ml")
    drain_spill = number(drain["evidence"], "drain_interval_spill_ml")
    if pour_spill >= 0 and drain_spill >= 0:
        for check, spill, phase in ((pour, pour_spill, "before the drain"),
                                    (drain, drain_spill, "during the drain interval")):
            if spill > MAX_SPILL_ML and check["passed"]:
                check["passed"] = False
                check["evidence"].update(status="failed", spill_error="Spill limit exceeded " + phase)
        return

    # Historical verdicts used cumulative spill snapshots in each step.
    pre_drain = [
        checks[key]["evidence"] for key in
        ("fill_vessels", "return_pour_beaker", "observe_upper")
        if number(checks[key]["evidence"], "receiver_ml") == 0
        and abs(number(checks[key]["evidence"], "valve_deg")) <= 3
        and number(checks[key]["evidence"], "spill_ml") >= 0
        and number(checks[key]["evidence"], "sim_time_s") >= 0
    ]
    if not pre_drain:
        return
    before = max(pre_drain, key=lambda row: row["sim_time_s"])
    pour = checks["fill_vessels"]
    pour["evidence"]["pour_spill_ml"] = before["spill_ml"]
    if before["spill_ml"] > MAX_SPILL_ML and pour["passed"]:
        pour["passed"] = False
        pour["evidence"].update(status="failed", spill_error="Spill limit exceeded before the drain")
    drain = checks["open_stopcock"]
    opened_at = number(drain["evidence"], "sim_time_s")
    if not (drain["passed"] and opened_at > before["sim_time_s"]):
        return
    drained = [
        checks[key]["evidence"] for key in ("open_stopcock", "close_stopcock", "observe_lower")
        if number(checks[key]["evidence"], "spill_ml") >= before["spill_ml"]
        and number(checks[key]["evidence"], "sim_time_s") >= opened_at
    ]
    if not drained:
        return
    after = max(drained, key=lambda row: row["sim_time_s"])
    new_spill = after["spill_ml"] - before["spill_ml"]
    drain["evidence"]["drain_interval_spill_ml"] = new_spill
    if new_spill > MAX_SPILL_ML:
        drain["passed"] = False
        drain["evidence"].update(status="failed", spill_error="Spill limit exceeded during the drain interval")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "communicating_vessels" or type(raw.get("seed")) is not int
            or raw.get("seed") != 50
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
    assess_levels(checks)
    assess_transfer_spill(checks)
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
