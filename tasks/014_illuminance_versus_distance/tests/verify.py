"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('arrived_near_with_meter', 'placed_near_released', 'near_shielded_and_steady', 'lifted_meter_arrived_far', 'placed_far_same_pose_released', 'far_shielded_and_unoccluded')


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


DARK_BACKGROUND_LX = 2.0


def valid_light_reading(row, side):
    return (
        row.get("full_curtain_closed") is True
        and 0.96 <= number(row, "curtain_closure_frac") <= 1
        and row.get("arm_in_beam") is False and row.get("body_occludes_probe") is False
        and 0 <= number(row, "reading_span_lx") <= 6
        and number(row, f"recorded_{side}_lux") > DARK_BACKGROUND_LX + 10
    )


def assess_illuminance(checks):
    near = checks["near_shielded_and_steady"]
    far = checks["far_shielded_and_unoccluded"]
    for check, side in ((near, "near"), (far, "far")):
        if check["passed"] and not valid_light_reading(check["evidence"], side):
            check["passed"] = False
            check["evidence"].update(status="failed", dependency_error="No valid shielded reading at this station")
    evidence = far["evidence"]
    evidence["reading_status"] = evidence["status"]
    evidence.pop("net_ratio_near_over_far", None)
    evidence["comparison"] = {"status": "blocked"}
    if not far["passed"]:
        return
    nearer = near["evidence"]
    if near["passed"] and 0 <= number(nearer, "time_s") < number(evidence, "time_s"):
        same_pose = (
            0 <= number(evidence, "sensor_z_diff_vs_near_mm") <= 5
            and 0 <= number(evidence, "orientation_diff_vs_near_deg") <= 6.5
        )
        evidence["comparison"] = {"status": "passed" if same_pose else "failed"}
        if same_pose:
            net_near = nearer["recorded_near_lux"] - DARK_BACKGROUND_LX
            net_far = evidence["recorded_far_lux"] - DARK_BACKGROUND_LX
            evidence["recorded_near_lux"] = nearer["recorded_near_lux"]
            evidence["net_ratio_near_over_far"] = round(net_near / net_far, 3)
            return
    # Keep the valid far reading in the record when the paired result is
    # unavailable. The original last point includes the comparison.
    far["passed"] = False
    evidence["status"] = "failed"


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "illuminance_distance" or type(raw.get("seed")) is not int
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
    # Historical observations may be blocked. A measured later criterion
    # can count even when an unrelated earlier criterion did not pass.
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")
    assess_illuminance(checks)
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
