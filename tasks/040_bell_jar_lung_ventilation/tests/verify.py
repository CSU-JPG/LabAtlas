"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('engage_loop', 'draw_diaphragm', 'observe_inflation', 'return_diaphragm', 'observe_deflation', 'withdraw')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


def apply_pull_dependency(checks):
    draw = checks["draw_diaphragm"]
    inflation = checks["observe_inflation"]
    inflation_evidence = inflation["evidence"]
    duration = inflation_evidence.get("condition_duration_s")
    if (not draw["passed"] and inflation["passed"]
            and type(duration) in (int, float) and duration >= 2):
        # A completed inflation observation already requires two seconds at
        # the same supported work stroke as the short draw observation.
        draw["passed"] = True
        draw["evidence"] = {**inflation_evidence, "observed_in": "observe_inflation"}
        draw["evidence"].pop("percent", None)
    pull_at = draw["evidence"].get("sim_time_s")
    for step in ("return_diaphragm", "observe_deflation", "withdraw"):
        check = checks[step]
        evidence = check["evidence"]
        at = evidence.get("sim_time_s")
        if check["passed"] and not (
            draw["passed"] and type(pull_at) in (int, float) and type(at) in (int, float)
            and 0 <= pull_at < at
        ):
            check["passed"] = False
            evidence.update(status="failed", dependency_error="No prior supported work stroke")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "bell_jar_lung_ventilation" or type(raw.get("seed")) is not int
            or raw.get("seed") != 78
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
    apply_pull_dependency(checks)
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
