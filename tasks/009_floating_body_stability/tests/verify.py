"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('afloat', 'trim_verified', 'high_center', 'high_right', 'low_seated', 'low_right', 'low_center')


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


READINGS = {
    "high_center": (211, 0), "high_right": (211, 30),
    "low_center": (100, 0), "low_right": (100, 30),
}
RELATIVE_ERROR_TOLERANCE = 0.10
OFFSET_TOLERANCE_MM = 30 * RELATIVE_ERROR_TOLERANCE
CENTER_TOLERANCE_MM = 2.0


def assess_angles(checks):
    for key, (height, mark) in READINGS.items():
        check = checks[key]
        evidence = check["evidence"]
        if not check["passed"]:
            continue
        angle = number(evidence, "pointer_deg")
        if not (
            evidence.get("settled") is True and abs(angle) <= (sys.float_info.max if mark else 0.5)
            and abs(number(evidence, "shaft_x_mm") - mark)
                <= (OFFSET_TOLERANCE_MM if mark else CENTER_TOLERANCE_MM) + 1e-9
            and height - 5.1 <= number(evidence, "shaft_height_mm") <= height + 5.1
        ):
            check["passed"] = False
            evidence.update(status="failed", dependency_error="No valid settled reading at this row and mark")
    # The last criterion keeps its original point for the reading and the
    # comparison. Record the low-center reading even when comparison is blocked.
    last = checks["low_center"]
    final = last["evidence"]
    final.pop("pointer_change_at_30_mm_deg", None)
    final["reading_status"] = final["status"]
    final["comparison"] = {"status": "blocked"}
    if not last["passed"]:
        return
    if all(checks[name]["passed"] for name in READINGS):
        offsets, changes = {}, {}
        for row in ("high", "low"):
            centered = checks[f"{row}_center"]["evidence"]
            displaced = checks[f"{row}_right"]["evidence"]
            offsets[row] = displaced["shaft_x_mm"] - centered["shaft_x_mm"]
            changes[row] = displaced["pointer_deg"] - centered["pointer_deg"]
        match = abs(offsets["high"] - offsets["low"]) <= OFFSET_TOLERANCE_MM + 1e-9
        final["comparison"] = {
            "status": "passed" if match else "failed",
            "offset_from_own_center_mm": offsets,
        }
        if match:
            final["pointer_change_at_30_mm_deg"] = changes
            return
    last["passed"] = False
    final["status"] = "failed"


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "floating_body_stability" or type(raw.get("seed")) is not int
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
    # Older floating-body results did not record a status for every step.
    for entry in checks.values():
        expected = "passed" if entry["passed"] else "failed"
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].setdefault("status", expected) not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_angles(checks)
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
