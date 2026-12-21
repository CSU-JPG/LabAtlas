"""Independent Harbor verifier; read evidence only from the collected sim path."""
import json
from pathlib import Path
import sys

STEP_CRITERIA = ('tare_balance', 'resuspend', 'reweigh', 'seat_sample', 'close_lid', 'start_cycle', 'finish_cycle', 'open_lid', 'unload_tube', 'remove_cap', 'aspirate', 'dispense', 'eject_tip', 'return_pipettor', 'reseal_sample', 'recover_sample', 'close_apparatus')


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate verdict key")
        result[key] = value
    return result


def invalid_constant(name):
    raise ValueError("Non-finite verdict value")


def in_range(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum


def balanced_start(evidence):
    start = evidence.get("start")
    tubes = evidence.get("tubes")
    if not isinstance(tubes, list) or len(tubes) != 2:
        return False
    seated = all(
        isinstance(tube, dict) and tube.get("tube") == name and tube.get("slot") == slot
        and tube.get("sealed") is True
        and in_range(tube.get("position_error_m"), 0, 0.002) and tube["position_error_m"] < 0.002
        and in_range(tube.get("axis_error_deg"), 0, 2) and tube["axis_error_deg"] < 2
        for tube, (name, slot) in zip(tubes, (("Tube1", 1), ("Tube2", 7)))
    )
    return (
        seated and isinstance(start, dict) and start.get("component") == "StartButton"
        and type(start.get("samples")) is int and start["samples"] > 0
        and in_range(start.get("stroke_m"), 1e-9, sys.float_info.max)
        and in_range(start.get("travel_m"), 0.95 * start["stroke_m"], sys.float_info.max)
        and in_range(evidence.get("mass_difference_g"), 0, 0.05)
        and type(evidence.get("lid_deg")) in (int, float) and abs(evidence["lid_deg"]) < 1
        and evidence.get("rpm") == 3000
    )


def cycle_finished(evidence):
    # This native process event is only emitted after an actual correctly
    # seated, balanced run reaches the end of its programmed interval.
    runs = evidence.get("completed_runs")
    return (
        isinstance(runs, list) and len(runs) == 1 and isinstance(runs[0], dict)
        and runs[0].get("executed_in_episode") is True
        and in_range(runs[0].get("hold_s"), 5, sys.float_info.max)
        and evidence.get("rpm") == 0
    )


def apply_cycle_dependencies(checks):
    start = checks["start_cycle"]
    if start["passed"] and not balanced_start(start["evidence"]):
        start["passed"] = False
        start["evidence"].update(status="failed", dependency_error="No balanced start with the lid closed")
    finish = checks["finish_cycle"]
    if finish["passed"] and not cycle_finished(finish["evidence"]):
        finish["passed"] = False
        finish["evidence"].update(status="failed", dependency_error="No completed centrifuge cycle")
    finished_at = finish["evidence"].get("sim_time_s")
    for step in ("open_lid", "unload_tube", "aspirate", "dispense", "recover_sample"):
        check = checks[step]
        at = check["evidence"].get("sim_time_s")
        if check["passed"] and not (
            finish["passed"] and in_range(finished_at, 0, sys.float_info.max)
            and in_range(at, finished_at, sys.float_info.max)
        ):
            check["passed"] = False
            check["evidence"].update(status="failed", dependency_error="No completed cycle before this step")


def assess(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing or unsafe trusted result")
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if (not isinstance(raw, dict) or raw.get("schema") != "labatlas-trial/1"
            or raw.get("task_id") != "centrifugal_separation" or type(raw.get("seed")) is not int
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
    apply_cycle_dependencies(checks)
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
