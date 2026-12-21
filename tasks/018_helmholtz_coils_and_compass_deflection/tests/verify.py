"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ("baseline", "forward", "center_off", "reverse", "final_off")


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


RELATIVE_ERROR_TOLERANCE = 0.10
FIELD_PER_AMP = (4 / 5) ** 1.5 * 4 * math.pi * 1e-7 * 200 / 0.205
EXPECTED_DEFLECTION_DEG = math.degrees(
    math.atan(FIELD_PER_AMP * 0.031 / 26e-6)
)


def valid_reading(row, sign):
    target_angle = sign * EXPECTED_DEFLECTION_DEG
    angle_tolerance = (
        RELATIVE_ERROR_TOLERANCE * EXPECTED_DEFLECTION_DEG if sign else 5
    )
    selector_tolerance = RELATIVE_ERROR_TOLERANCE * 23 if sign else 3
    current_ma = number(row, "current_ma")
    current_ok = (
        abs(current_ma - sign * 31) <= 31 * RELATIVE_ERROR_TOLERANCE + 1e-9
        if sign
        else abs(current_ma) < 0.3
    )
    return (
        number(row, "stable_s") >= 1.1
        and number(row, "sim_time_s") >= 0
        and 0 <= number(row, "horizontal_offset_mm") <= 4
        and abs(number(row, "height_error_mm")) <= 3
        and 0 <= number(row, "compass_speed_mm_s") < 5
        and math.cos(math.radians(5)) <= number(row, "compass_up_z") <= 1 + 1e-9
        and abs(number(row, "selector_deg") - sign * 23)
        <= selector_tolerance + 1e-9
        and current_ok
        and abs(number(row, "needle_speed_deg_s")) < 3
        and abs(number(row, "needle_deg") - target_angle)
        <= angle_tolerance + 1e-9
    )


def fail(check, message):
    check["passed"] = False
    check["evidence"].update(status="failed", dependency_error=message)


def assess_readings(checks):
    signs = (0, 1, 0, -1, 0)
    for step, sign in zip(STEP_CRITERIA, signs):
        check = checks[step]
        if check["passed"] and not valid_reading(check["evidence"], sign):
            fail(check, "No qualifying settled reading")

    for step, powered, sign in (
        ("center_off", "forward", 1),
        ("final_off", "reverse", -1),
    ):
        check = checks[step]
        if not check["passed"]:
            continue
        off = check["evidence"]
        trigger = off.get("after_powered")
        if not isinstance(trigger, dict) or not (
            0 <= number(trigger, "sim_time_s") < number(off, "sim_time_s")
            and sign * number(trigger, "selector_deg") > 16
            and sign * number(trigger, "current_ma") >= 0.3
        ):
            fail(check, f"No preceding {powered} reading")
            continue
        if step == "center_off":
            reverse_power = checks["reverse"]["evidence"].get("powered_at")
            if isinstance(reverse_power, dict) and (
                number(reverse_power, "sim_time_s") < number(off, "sim_time_s")
            ):
                fail(check, "The center-off reading followed reverse current")

    baseline, forward, reverse = (
        checks[step] for step in ("baseline", "forward", "reverse")
    )
    comparison = {"status": "blocked"}
    if all(check["passed"] for check in (baseline, forward, reverse)):
        zero, pos, neg = (
            check["evidence"] for check in (baseline, forward, reverse)
        )
        forward_power = pos.get("powered_at")
        reverse_power = neg.get("powered_at")
        if (
            isinstance(forward_power, dict)
            and isinstance(reverse_power, dict)
            and number(zero, "sim_time_s") < min(
                number(forward_power, "sim_time_s"),
                number(reverse_power, "sim_time_s"),
            )
        ):
            forward_deg = math.remainder(pos["needle_deg"] - zero["needle_deg"], 360)
            reverse_deg = math.remainder(neg["needle_deg"] - zero["needle_deg"], 360)
            comparison = {
                "status": "passed",
                "baseline_deg": zero["needle_deg"],
                "forward_deflection_deg": forward_deg,
                "reverse_deflection_deg": reverse_deg,
                "magnitude_difference_deg": abs(abs(forward_deg) - abs(reverse_deg)),
            }
        else:
            fail(reverse, "No readings in both powered directions after baseline")

    reverse["evidence"]["comparison"] = comparison

def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(
            handle,
            object_pairs_hook=no_duplicates,
            parse_constant=invalid_constant,
        )
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != "labatlas-trial/1"
        or raw.get("task_id") != "helmholtz_compass"
        or type(raw.get("seed")) is not int
        or raw.get("seed") != 54
        or raw.get("termination_reason")
        not in {"finished", "wall_clock", "steps"}
    ):
        raise ValueError("Unscorable task identity or termination")
    verdict = raw.get("evaluation")
    if not isinstance(verdict, dict) or type(verdict.get("success")) is not bool:
        raise ValueError("Malformed verdict")
    checks = verdict.get("scoring_checks")
    if not isinstance(checks, dict) or tuple(checks) != STEP_CRITERIA:
        raise ValueError("Wrong scoring contract")
    if any(
        not isinstance(entry, dict)
        or type(entry.get("passed")) is not bool
        or not isinstance(entry.get("evidence"), dict)
        for entry in checks.values()
    ):
        raise ValueError("Invalid check evidence")
    for entry in checks.values():
        allowed = ("passed",) if entry["passed"] else ("failed", "blocked")
        if entry["evidence"].get("status") not in allowed:
            raise ValueError("Step status disagrees with the physical verdict")
    if verdict["success"] != all(entry["passed"] for entry in checks.values()):
        raise ValueError("Inconsistent predicate conjunction")

    assess_readings(checks)
    score = sum(entry["passed"] for entry in checks.values()) / len(STEP_CRITERIA)
    return score, checks


def main(source, target):
    try:
        score, checks = assess(source)
    except (ValueError, OSError) as exc:
        (target / "infrastructure_error.json").write_text(
            json.dumps({"infrastructure_error": str(exc)}) + "\n",
            encoding="utf-8",
        )
        return 1
    (target / "reward.json").write_text(
        json.dumps({"reward": score}) + "\n", encoding="utf-8"
    )
    (target / "reward.txt").write_text(f"{score}\n", encoding="utf-8")
    (target / "scoring_evidence.json").write_text(
        json.dumps(checks) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
