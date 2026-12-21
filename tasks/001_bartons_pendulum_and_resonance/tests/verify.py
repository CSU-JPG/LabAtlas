"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
import math
from pathlib import Path
import sys

STEP_CRITERIA = ('mount_same_marker', 'mount_short_marker', 'settle_pendulums', 'grasp_driver', 'draw_driver', 'release_driver', 'clear_swing', 'compare_amplitudes')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


REPORT_PATH = Path("/workspace/amplitude_report.json")
# Worst error at 8, 12 or 24 fps plus half a pixel of endpoint uncertainty,
# rounded up. The short cone spans only about two pixels peak to peak.
TOLERANCES = {"same_amplitude_mm": 4.5, "short_amplitude_mm": 1.3,
              "same_amplitude_deg": 0.6, "short_amplitude_deg": 1.3}


def positive_number(value):
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def larger(same, short):
    if same == short:
        return "equal"
    return "same" if same > short else "short"


def grade_report(entry, report_path):
    evidence = entry["evidence"]
    if not all(positive_number(evidence.get(key)) for key in TOLERANCES):
        raise ValueError("Missing physical amplitude measurements")
    try:
        if report_path.is_symlink() or not report_path.is_file() or report_path.stat().st_size > 4096:
            raise ValueError("Amplitude report missing or oversized")
        report = json.loads(report_path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicates,
                            parse_constant=invalid_constant)
        if not isinstance(report, dict) or not all(positive_number(report.get(k)) for k in TOLERANCES):
            raise ValueError("Expected four positive numeric amplitudes")
        errors = {k: abs(report[k] - evidence[k]) for k in TOLERANCES}
        evidence["reported_amplitudes"] = {k: report[k] for k in TOLERANCES}
        evidence["absolute_errors"] = errors
        evidence["absolute_tolerances"] = TOLERANCES
        for field, unit in (("larger_lateral", "mm"), ("larger_angular", "deg")):
            keys = ("same_amplitude_" + unit, "short_amplitude_" + unit)
            value = report.get(field)
            if value not in ("same", "short", "equal"):
                raise ValueError("Missing or invalid comparison: " + field)
            evidence[field] = value
            if any(value != larger(row[keys[0]], row[keys[1]]) for row in (report, evidence)):
                raise ValueError("Incorrect comparison: " + field)
        if any(errors[k] > limit and not math.isclose(errors[k], limit, rel_tol=1e-12)
               for k, limit in TOLERANCES.items()):
            raise ValueError("Amplitude estimate outside calibrated tolerance")
    except (ValueError, OSError, RecursionError) as exc:
        entry["passed"] = False
        evidence.update(status="failed", report_error=str(exc))


def same_release(release, observation):
    if not release["passed"]:
        return False
    released_at = release["evidence"].get("release_at_s")
    observed_at = observation.get("sim_time_s")
    elapsed = observation.get("observed_s")
    # Native physics samples both cones at 480 Hz, from 3.0 through 13.5 s.
    return (
        positive_number(released_at) and positive_number(observed_at)
        and elapsed == 13.5 and observation.get("observation_samples") == 5041
        and math.isclose(observed_at - released_at, elapsed, rel_tol=0, abs_tol=1e-8)
    )


def assess(path, report_path=REPORT_PATH):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "barton_pendulum" or type(raw.get("seed")) is not int
            or raw.get("seed") != 88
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
    if final["passed"]:
        evidence = final["evidence"]
        if same_release(checks["release_driver"], evidence):
            grade_report(final, report_path)
        else:
            final["passed"] = False
            evidence.update(status="failed", release_error="No matching continuous window after a valid release")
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
