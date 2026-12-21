"""Check independent verifier rewards and compatibility with old records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from verify import assess, STEP_CRITERIA


def write_result(path, passed, policy):
    checks = {}
    for key in STEP_CRITERIA:
        success = key in passed
        checks[key] = {"passed": success, "evidence": {
            "status": "passed" if success else "failed",
            "sim_time_s": 3.,
        }}
    if policy == "ordered_progress":
        for key in STEP_CRITERIA[len(passed):]:
            checks[key]["evidence"]["status"] = "blocked"
    path.write_text(json.dumps({
        "schema": "labatlas-trial/1", "task_id": "culture_plate_incubation_retrieval",
        "seed": 43, "termination_reason": "finished",
        "evaluation": {
            "success": all(row["passed"] for row in checks.values()),
            "scoring_policy": policy, "scoring_checks": checks,
        },
    }))


def test_independent_later_event_scores_without_prefix():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        write_result(path, {"shelf_release"}, "independent_progress")
        score, checks = assess(path)
    assert score == 1 / len(STEP_CRITERIA)
    assert checks["shelf_release"]["passed"]
    assert checks["cabinet_pickup"]["evidence"]["status"] == "failed"


def test_old_ordered_result_keeps_prefix_score():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        write_result(path, {"cabinet_pickup"}, "ordered_progress")
        score, _ = assess(path)
    assert score == 1 / len(STEP_CRITERIA)


if __name__ == "__main__":
    test_independent_later_event_scores_without_prefix()
    test_old_ordered_result_keeps_prefix_score()
    print("2 scoring checks passed")
