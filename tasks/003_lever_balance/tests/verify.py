"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('lift_50g', 'hang_50g_on_left', 'observe_single_load_tilt', 'restore_horizontal', 'lift_100g', 'hang_100g_on_right', 'observe_free_balance')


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


def assess_support(checks):
    # These duration records are produced by the native hook/contact observer
    # only after a continuous qualified interval. The earlier tilt has no
    # bearing on the second hanger or the hands-off two-load observation.
    for name in ("hang_50g_on_left", "hang_100g_on_right"):
        check = checks[name]
        row = check["evidence"]
        when = number(row, "time_s")
        contact = number(row, "hanger_contact_s")
        set_result(check, number(row, "continuous_s") + 1e-9 >= 0.10
                   and number(row, "rise_m") >= 0.020 and 0 <= contact <= when
                   and when - contact <= 0.05 + 1e-9)
    final = checks["observe_free_balance"]
    row = final["evidence"]
    moments = row.get("load_moments_Nm")
    valid = (
        number(row, "time_s") >= 0 and number(row, "continuous_s") + 1e-9 >= 3.0
        and math.isfinite(number(row, "beam_angle_deg")) and math.isfinite(number(row, "angular_speed_deg_s"))
        and isinstance(moments, list) and len(moments) == 2
        and all(type(value) in (int, float) and abs(value) <= sys.float_info.max / 2 for value in moments)
    )
    set_result(final, valid)
    if valid:
        row["net_load_moment_Nm"] = sum(moments)


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "lever_balance" or type(raw.get("seed")) is not int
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
    assess_support(checks)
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
