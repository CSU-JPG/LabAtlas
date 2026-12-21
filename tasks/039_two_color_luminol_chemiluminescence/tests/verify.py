"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('add_luminol_and_return_vial', 'pour_water_and_return_cylinder', 'magnetic_stir_to_dissolution', 'pour_formalin_and_return_cylinder', 'transfer_solution_to_reactor', 'pour_peroxide_and_return_cylinder', 'observe_two_color_chemiluminescence')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "luminol_two_color_chemiluminescence" or type(raw.get("seed")) is not int
            or raw.get("seed") != 44
            or raw.get("termination_reason") not in {"finished", "wall_clock", "steps"}):
        raise ValueError("Unscorable task identity or termination")
    verdict = raw.get("evaluation")
    if not isinstance(verdict, dict) or type(verdict.get("success")) is not bool:
        raise ValueError("Malformed verdict")
    if verdict.get("scoring_policy") != "independent_progress":
        raise ValueError("Unsupported scoring policy")
    checks = verdict.get("scoring_checks")
    if not isinstance(checks, dict):
        raise ValueError("Wrong scoring contract")
    if tuple(checks) != STEP_CRITERIA:
        raise ValueError("Wrong scoring contract")
    if any(not isinstance(entry, dict) or type(entry.get("passed")) is not bool
           or not isinstance(entry.get("evidence"), dict) for entry in checks.values()):
        raise ValueError("Invalid check evidence")
    for entry in checks.values():
        expected = "passed" if entry["passed"] else "failed"
        if entry["evidence"].get("status") != expected:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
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
