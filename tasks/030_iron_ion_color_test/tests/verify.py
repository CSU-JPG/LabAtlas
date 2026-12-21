"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('iron_iii_sample', 'iron_ii_sample', 'aspirate_indicator', 'dose_iron_iii', 'dose_iron_ii', 'compare_and_return')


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


TUBES = {"FeCl3": "iron_iii", "FeCl2": "iron_ii"}
PHYSICS_HZ = 240
RELATIVE_ERROR_TOLERANCE = 0.10
TARGET_SAMPLE_ML = 5.0


def set_status(check, passed):
    if passed or check["passed"]:
        check["passed"] = passed
        check["evidence"]["status"] = "passed" if passed else "failed"


def sample_prepared(row):
    return (
        abs(number(row, "transferred_ml") - TARGET_SAMPLE_ML) <= TARGET_SAMPLE_ML * RELATIVE_ERROR_TOLERANCE + 1e-12
        and 0 <= number(row, "cross_sample_ml") < 0.00001
    )


def landed_times(trace, tube):
    events = trace.get("events")
    if trace.get("events_omitted") != 0 or not isinstance(events, list):
        return []
    return sorted(event["tick"] / PHYSICS_HZ for event in events
                  if isinstance(event, dict) and event.get("event") == "liquid_contact"
                  and event.get("tube") == tube and type(event.get("tick")) is int and event["tick"] >= 0)


def assess_tubes(checks, trace):
    counts = trace.get("landed_by_tube")
    for tube, name in TUBES.items():
        sample = checks[f"{name}_sample"]
        measured = sample["evidence"]
        prepared = sample_prepared(measured)
        at = number(measured, "sim_time_s")
        landed = landed_times(trace, tube)
        total = counts.get(tube) if isinstance(counts, dict) else None
        before_dosing = (
            0 <= at and ((landed and at <= landed[0]) or total == 0)
        )
        if prepared:
            measured["sample_volume_status"] = "passed"
        cup_returned = (
            0 <= number(measured, "cup_distance_m") <= 0.007
            and number(measured, "cup_upright_dot") >= 0.995
        )
        if before_dosing or sample["passed"]:
            set_status(sample, prepared and cup_returned)

        dose = checks[f"dose_{name}"]
        row = dose["evidence"]
        # A final count includes drops added after the native step passed.
        # The clearance was measured at release, not at a later mouth entry.
        valid_count = row.get("drops") == 3 and (total == 3 or total is None)
        observed_order = len(landed) == 3 and 0 <= at <= landed[0]
        trace_complete = trace.get("events_omitted") == 0 and isinstance(trace.get("events"), list)
        legacy_order = not trace_complete and dose["passed"] and row.get("premature_dose") is False and (
            0 <= at < number(row, "sim_time_s")
        )
        set_status(dose, prepared and valid_count and number(row, "tip_clearance_m") >= 0.004
                   and (observed_order or legacy_order))


def measured_colour(layers, target, tolerance):
    # Average the optical layers into a single three-channel colour. The
    # separation must not grow when a colour is repeated in more layers.
    if not isinstance(layers, list) or not layers:
        return None
    if len(layers) == 3 and all(type(channel) in (int, float) for channel in layers):
        layers = [layers]
    for layer in layers:
        if not isinstance(layer, list) or len(layer) != 3 or not all(
            type(channel) in (int, float) and 0 <= channel <= 1
            and abs(channel - reference) <= tolerance + 1e-12
            for channel, reference in zip(layer, target)
        ):
            return None
    return [math.fsum(channels) / len(layers) for channels in zip(*layers)]


def assess_comparison(checks, trace):
    check = checks["compare_and_return"]
    row = check["evidence"]
    landed = [t for tube in TUBES for t in landed_times(trace, tube)]
    at = number(row, "sim_time_s")
    returned = (
        number(row, "stable_s") >= 2
        and 0 <= number(row, "dropper_distance_m") <= 0.007
        and number(row, "dropper_upright_dot") >= 0.995
        and row.get("dropper_gripper_contact") is False
        and (any(t < at for t in landed) or check["passed"])
    )
    if "dropper_distance_m" in row:
        row["dropper_return_status"] = "passed" if returned else "failed"
    else:
        row["dropper_return_status"] = "blocked"

    doses_valid = all(checks[f"dose_{name}"]["passed"] for name in TUBES.values())
    observed_until = max(
        (number(entry["evidence"], "sim_time_s") for entry in checks.values()
         if number(entry["evidence"], "sim_time_s") >= 0), default=0
    )
    chemistry_observed = check["passed"] or (landed and observed_until - max(landed) + 1e-9 >= 2)
    comparison = {"status": "blocked"}
    if doses_valid and chemistry_observed:
        colours = trace.get("final_rgb_by_tube")
        colours = colours if isinstance(colours, dict) else {}
        product = measured_colour(row.get("iron_iii_rgb", colours.get("FeCl3")), (0.53, 0.014, 0.024), 0.015)
        control = measured_colour(row.get("iron_ii_rgb", colours.get("FeCl2")), (0.75, 0.85, 0.7), 0.035)
        comparison["status"] = "failed"
        if product is not None and control is not None:
            separation = math.dist(product, control)
            row["rgb_separation"] = separation
            comparison["status"] = "passed" if separation >= 0.35 else "failed"
    row["comparison"] = comparison
    set_status(check, returned and comparison["status"] == "passed")


def assess_iron_samples(checks):
    trace = checks["dose_iron_iii"]["evidence"].get("delivery_trace")
    trace = trace if isinstance(trace, dict) else {}
    assess_tubes(checks, trace)
    assess_comparison(checks, trace)


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "iron_ion_test" or type(raw.get("seed")) is not int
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
    assess_iron_samples(checks)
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
