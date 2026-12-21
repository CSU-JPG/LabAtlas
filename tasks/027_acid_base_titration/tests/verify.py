"""Combine trusted simulation progress and the agent's titration report."""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = (
    "position_pipette_over_acid",
    "aspirate_acid_aliquot",
    "position_pipette_over_flask",
    "dispense_aliquot_into_flask",
    "position_flask_under_burette",
    "mix_and_reach_endpoint",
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


REPORT_PATH = Path("/workspace/titration_report.json")
REPORT_FIELDS = ("base_delivered_ml", "acid_concentration_mol_l")
RELATIVE_ERROR_TOLERANCE = Fraction("0.10")
CONCENTRATION_PER_ML = Fraction("0.1000") / Fraction("5.00")


def assess_report(path, reference_volume_ml=None):
    assessment = {
        "passed": False,
        "arithmetic_passed": False,
        "measurement_status": "blocked" if reference_volume_ml is None else "failed",
        "relative_error_tolerance": float(RELATIVE_ERROR_TOLERANCE),
    }
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
            raise ValueError("Missing or unsafe titration report")
        report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates,
                            parse_int=Decimal, parse_float=Decimal, parse_constant=invalid_constant)
        if not isinstance(report, dict):
            raise ValueError("Expected a JSON object")
        for field in REPORT_FIELDS:
            value = report.get(field)
            if not isinstance(value, Decimal) or not (0 < float(value) <= sys.float_info.max):
                raise ValueError(f"Expected a positive finite number for {field}")
            assessment[field] = float(value)
        # Rational arithmetic keeps both inclusive decimal boundaries exact.
        volume, concentration = (Fraction(report[field]) for field in REPORT_FIELDS)
        expected = CONCENTRATION_PER_ML * volume
        arithmetic_error = abs(concentration - expected)
        assessment["calculated_from_report_mol_l"] = float(expected)
        assessment["arithmetic_error_mol_l"] = float(arithmetic_error)
        assessment["arithmetic_passed"] = arithmetic_error <= RELATIVE_ERROR_TOLERANCE * expected
        if reference_volume_ml is None:
            return assessment

        trusted_volume = Fraction(str(reference_volume_ml))
        references = (trusted_volume, CONCENTRATION_PER_ML * trusted_volume)
        ratios = {field: abs(value - reference) / reference
                  for field, value, reference in zip(REPORT_FIELDS, (volume, concentration), references)}
        assessment["trusted_reference"] = dict(zip(REPORT_FIELDS, map(float, references)))
        assessment["relative_errors"] = {
            field: float(ratio) if ratio <= sys.float_info.max else None for field, ratio in ratios.items()
        }
        measurement_passed = all(ratio <= RELATIVE_ERROR_TOLERANCE for ratio in ratios.values())
        assessment["measurement_status"] = "passed" if measurement_passed else "failed"
        assessment["passed"] = assessment["arithmetic_passed"] and measurement_passed
        if not measurement_passed:
            assessment["error"] = "Reported values disagree with the calibrated titration"
        elif not assessment["arithmetic_passed"]:
            assessment["error"] = "Concentration disagrees with the reported volume"
    except (ValueError, InvalidOperation, OSError, RecursionError) as exc:
        assessment["error"] = str(exc)
    return assessment


def reading(evidence, field):
    value = evidence.get(field)
    if type(value) in (int, float) and abs(value) <= sys.float_info.max:
        return value
    return math.nan


def has_titration_measurements(checks):
    draw = checks["aspirate_acid_aliquot"]
    sample = checks["dispense_aliquot_into_flask"]
    placement = checks["position_flask_under_burette"]
    final = checks["mix_and_reach_endpoint"]
    if all(step["passed"] for step in (draw, sample, placement, final)):
        # The native ordered scorer attests these measurements on a full data path.
        return True
    evidence = final["evidence"]
    initial = reading(evidence, "initial_reading_ml")
    final_reading = reading(evidence, "final_reading_ml")
    placed_reading = reading(placement["evidence"], "initial_reading_ml")
    delivered = reading(evidence, "titrant_into_flask_ml")
    loss = reading(evidence, "burette_inventory_loss_ml")
    return (
        4.5 <= reading(draw["evidence"], "acid_aspirated_ml") <= 5.5
        and 4.5 <= reading(sample["evidence"], "sample_delivered_ml") <= 5.5
        and 0 <= initial < final_reading
        and (math.isnan(placed_reading) or math.isclose(initial, placed_reading, abs_tol=1e-9))
        and delivered > 0 and abs(loss - delivered) <= 0.01
    )


def assess(path, report_path=REPORT_PATH):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "acid_base_titration" or type(raw.get("seed")) is not int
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
    final = checks[STEP_CRITERIA[-1]]
    evidence = final["evidence"]
    # Physical endpoint evidence is independently useful if a reading or report
    # is missing. This criterion retains one point for completing both outcomes.
    physical_endpoint = final["passed"] or (
        evidence.get("pale_pink") is True
        and 0 <= reading(evidence, "valve_angle_deg") <= 1
        and reading(evidence, "closed_endpoint_s") + 1e-9 >= 5
        and reading(evidence, "flask_mixing_reversal_m") >= 0.001
        and reading(evidence, "titrant_into_flask_ml") > 0
        and abs(reading(evidence, "burette_inventory_loss_ml")
                - reading(evidence, "titrant_into_flask_ml")) <= 0.01
    )
    reference_volume = None
    if has_titration_measurements(checks):
        initial = reading(evidence, "initial_reading_ml")
        final_reading = reading(evidence, "final_reading_ml")
        # Earlier trusted exports can carry the calibrated difference directly.
        measured_volume = final_reading - initial if 0 <= initial < final_reading else reading(evidence, "titrant_ml")
        if measured_volume > 0:
            reference_volume = measured_volume
    report = assess_report(report_path, reference_volume)
    evidence["physical_status"] = "passed" if physical_endpoint else evidence["status"]
    evidence["report"] = report
    final["passed"] = physical_endpoint and report["passed"]
    if final["passed"]:
        evidence["status"] = "passed"
    elif physical_endpoint or evidence["status"] == "failed":
        evidence["status"] = "failed"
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
