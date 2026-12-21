"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('cabinet_pickup', 'door_dock', 'first_open', 'shelf_release', 'first_closed', 'ready_at_w', 'second_open', 'retrieved_p01', 'second_closed', 'observation_release')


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


# Lower bound from the frozen simulator timer, including at maximum acceleration.
MIN_VIRTUAL_WAIT_SIM_S = 86400 / 2880


def require_prior_event(checks, step, prior, minimum_delay=0):
    check = checks[step]
    if not check["passed"]:
        return
    earlier = checks[prior]
    before = number(earlier["evidence"], "sim_time_s")
    after = number(check["evidence"], "sim_time_s")
    if earlier["passed"] and 0 <= before < after and after - before + 1e-9 >= minimum_delay:
        return
    check["passed"] = False
    check["evidence"].update(status="failed", dependency_error=f"No valid preceding {prior} event")


def assess_carrier_sequence(checks):
    # Native events are recorded only for the original carrier, plate and lid.
    # The retrieval event already checks actual open-door shelf extraction.
    require_prior_event(checks, "first_closed", "shelf_release")
    require_prior_event(checks, "ready_at_w", "first_closed", MIN_VIRTUAL_WAIT_SIM_S)
    for step in ("second_open", "retrieved_p01"):
        require_prior_event(checks, step, "ready_at_w")
    for step in ("second_closed", "observation_release"):
        require_prior_event(checks, step, "retrieved_p01")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "culture_plate_incubation_retrieval" or type(raw.get("seed")) is not int
            or raw.get("seed") != 43
            or raw.get("termination_reason") not in {"finished", "wall_clock", "steps"}):
        raise ValueError("Unscorable task identity or termination")
    verdict = raw.get("evaluation")
    if not isinstance(verdict, dict) or type(verdict.get("success")) is not bool:
        raise ValueError("Malformed verdict")
    checks = verdict.get("scoring_checks")
    if not isinstance(checks, dict):
        raise ValueError("Wrong scoring contract")
    aliases = {"ready_at_W": "ready_at_w", "retrieved_P01": "retrieved_p01"}
    checks = {aliases[key] if key in aliases and aliases[key] not in checks else key: value
              for key, value in checks.items()}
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
    assess_carrier_sequence(checks)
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
