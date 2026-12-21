"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('observe_50g', 'observe_100g', 'observe_150g', 'return_masses')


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


def actual_load(row, count):
    ids = row.get("mass_ids")
    return (
        isinstance(ids, list) and len(ids) == count
        and all(type(i) is int and 0 <= i < 3 for i in ids) and len(set(ids)) == count
        and number(row, "added_mass_g") == 50 * count
    )


def within_extension_tolerance(extension, expected):
    error = abs(extension - expected)
    limit = 0.10 * expected
    return error <= limit or math.isclose(error, limit, rel_tol=0, abs_tol=1e-12)


def assess_loads(checks):
    # The native extension is already relative to the same unloaded
    # tray baseline, captured once at the start of this episode.
    had_load = []
    for count, step in enumerate(STEP_CRITERIA[:-1], 1):
        check = checks[step]
        row = check["evidence"]
        at = number(row, "time_s")
        if actual_load(row, count) and at >= 0:
            had_load.append(at)
        if not check["passed"]:
            continue
        measured, expected = number(row, "extension_m"), number(row, "expected_extension_m")
        if not (
            actual_load(row, count) and number(row, "continuous_s") + 1e-9 >= 2
            and row.get("hands_touch_load") is False
            and abs(number(row, "tray_vertical_speed_m_s")) <= 0.005
            and expected > 0 and within_extension_tolerance(measured, expected)
        ):
            check["passed"] = False
            row.update(status="failed", dependency_error="No valid extension reading for this load")

    returned = checks["return_masses"]
    if not returned["passed"]:
        return
    row = returned["evidence"]
    at = number(row, "time_s")
    pockets = row.get("pocket_by_mass")
    observations = row.get("load_observations", {})
    if isinstance(observations, dict):
        for count, observation in observations.items():
            if (count in {"1", "2", "3"} and isinstance(observation, dict)
                    and actual_load(observation, int(count))
                    and number(observation, "time_s") >= 0):
                had_load.append(number(observation, "time_s"))
    if not (
        any(t < at for t in had_load) and number(row, "continuous_s") + 1e-9 >= 0.25
        and isinstance(pockets, dict) and set(pockets) == {"0", "1", "2"}
        and all(type(i) is int and 0 <= i < 3 for i in pockets.values())
        and len(set(pockets.values())) == 3
        and abs(number(row, "extension_m")) <= 0.002
        and abs(number(row, "tray_vertical_speed_m_s")) <= 0.005
    ):
        returned["passed"] = False
        row.update(status="failed", dependency_error="No stable return to distinct pockets after a load")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "hookes_law" or type(raw.get("seed")) is not int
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
    # Historical observations may be blocked. A measured later criterion
    # can count even when an unrelated earlier criterion did not pass.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_loads(checks)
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
