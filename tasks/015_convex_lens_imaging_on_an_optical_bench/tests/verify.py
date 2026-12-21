"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = (
    "light_source",
    "set_first_distance",
    "focus_first_image",
    "set_second_distance",
    "focus_second_image",
    "observe_final_image",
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


RELATIVE_ERROR_TOLERANCE = 0.10
FOCAL_LENGTH_MM = 100
PUPIL_DIAMETER_MM = 48


def distance_record(row, target, duration):
    return (
        row.get("illuminated") is True and number(row, "stable_s") >= duration
        and abs(number(row, "object_distance_mm") - target) <= target * RELATIVE_ERROR_TOLERANCE + 1e-9
        and abs(number(row, "lens_speed_mm_s")) < 2
        and abs(number(row, "screen_speed_mm_s")) < 2
    )


def focus_record(row, target, duration):
    if not distance_record(row, target, duration):
        return False
    object_mm = row["object_distance_mm"]
    image_mm = number(row, "image_distance_mm")
    plane_mm = FOCAL_LENGTH_MM * object_mm / (object_mm - FOCAL_LENGTH_MM)
    blur_mm = PUPIL_DIAMETER_MM * abs(1 - image_mm / plane_mm)
    row["focus_error_mm"] = abs(image_mm - plane_mm) if math.isfinite(image_mm) else None
    return (
        0 < image_mm and abs(image_mm - plane_mm) <= 4 + 1e-9
        and 0 <= number(row, "blur_mm") < 1.2 and blur_mm < 1.2
    )


def use_witness(check, witness, source):
    check.update(passed=True, evidence={**witness, "status": "passed", "observed_in": source})


def assess_lens_settings(checks):
    final = checks["observe_final_image"]
    final_row = final["evidence"]
    set_result(final, focus_record(final_row, 200, 2.0)
               and number(final_row, "hand_rail_clearance_mm") >= 100)

    for label, target in (("first", 150), ("second", 200)):
        focus_name = f"focus_{label}_image"
        focus = checks[focus_name]
        set_result(focus, focus_record(focus["evidence"], target, 0.18))
        if not focus["passed"] and label == "second" and final["passed"]:
            use_witness(focus, final_row, "observe_final_image")
        distance = checks[f"set_{label}_distance"]
        set_result(distance, distance_record(distance["evidence"], target, 0.18))
        # A continuous in-focus reading also proves the distance and stillness
        # conditions for its own setting.
        if not distance["passed"] and focus["passed"]:
            use_witness(distance, focus["evidence"], focus_name)

    first, second = (checks[name] for name in ("focus_first_image", "focus_second_image"))
    comparison = {"status": "blocked"}
    if first["passed"] and second["passed"]:
        first_mm = first["evidence"]["image_distance_mm"]
        second_mm = second["evidence"]["image_distance_mm"]
        comparison = {
            "status": "passed",
            "first_image_distance_mm": first_mm,
            "second_image_distance_mm": second_mm,
            "image_distance_change_mm": second_mm - first_mm,
        }
    final_row["comparison"] = comparison


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "long_optical_bench" or type(raw.get("seed")) is not int
            or raw.get("seed") != 0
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
    assess_lens_settings(checks)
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
