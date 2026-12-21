"""Check independent copper and aqua progress and old verdict compatibility."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

TASK = Path(__file__).resolve().parents[1]
HARBOR = TASK.parents[1]
sys.path[:0] = [str(TASK / "environment/sim"), str(HARBOR)]

from verify import assess, STEP_CRITERIA


def result_file(path, passed, policy="independent_progress"):
    checks = {}
    for key in STEP_CRITERIA:
        success = key in passed
        checks[key] = {"passed": success, "evidence": {
            "status": "passed" if success else "failed", "time_s": 2.,
        }}
    if policy == "ordered_progress":
        for key in STEP_CRITERIA[len(passed):]:
            checks[key]["evidence"]["status"] = "blocked"
    path.write_text(json.dumps({
        "schema": "labatlas-trial/1", "task_id": "copper_aqua_complex", "seed": 98,
        "termination_reason": "finished",
        "evaluation": {
            "success": all(row["passed"] for row in checks.values()),
            "scoring_policy": policy, "scoring_checks": checks,
        },
    }))


def test_independent_later_progress_receives_credit():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        result_file(path, {"sand_water"})
        score, checks = assess(path)
    assert score == 1 / len(STEP_CRITERIA)
    assert checks["sand_water"]["passed"]
    assert checks["copper_added"]["evidence"]["status"] == "failed"


def test_copper_water_and_sand_water_score_without_sand_added():
    sys.path.insert(0, str(TASK / "environment/sim"))
    from runtime import Checks

    class Dry:
        received = {"S1": {"S1": .12, "S2": 0.}, "S2": {"S1": 0., "S2": .10}}

        def volume_g(self, name):
            return {"S1": .12, "S2": .11}[name]

    class Process:
        dry = Dry()
        received = {"S1": {"S1": 8., "S2": 0.}, "S2": {"S1": 0., "S2": 0.}}
        dissolved = {"S1": .97, "S2": 0.}

        def volume(self, name):
            return self.received[name]["S1"] + self.received[name]["S2"]

        def colour(self, name):
            return (1., 1., 1.)

    cfg = {
        "physics_hz": 24, "target_water_ml": 8., "water_tolerance_ml": .8,
        "target_dry_g": .12, "dry_tolerance_g": .012, "water_before_limit_ml": .05,
        "cross_water_ml": .4, "cross_solid_g": .012, "copper_dissolved_min_fraction": .95,
        "sand_min_g": .108, "cup_return_m": .015, "cup_upright_cos": .99,
        "tube_seating_m": .005, "dry_comparison_s": 1.5, "final_comparison_s": 2.5,
    }
    pose = np.zeros(3)
    rotation = Rotation.identity()
    checks = Checks.__new__(Checks)
    checks.cfg, checks.process = cfg, Process()
    checks.cup_start = {"C1": pose.copy()}
    checks.tube_start = {"S1": pose.copy(), "S2": pose.copy()}
    checks.criteria = ("copper_added", "sand_added", "copper_water", "sand_water", "compared")
    checks.passed = {}
    checks.latest = {key: {} for key in checks.criteria}
    checks._ticks = {key: 0 for key in checks.criteria}
    checks.dry_ticks = checks.compare_ticks = 0
    checks.dry_control_time_s = None
    checks.sand_dry_too_early = checks.sand_water_too_early = checks.tubes_displaced = False

    cups = {"C1": (pose.copy(), rotation)}
    tubes = {"S1": (pose.copy(), rotation), "S2": (pose.copy(), rotation)}
    checks.update(24, cups, tubes)
    checks.process.received["S2"]["S2"] = 8.
    checks.process.dissolved["S2"] = 0.
    checks.update(48, cups, tubes)

    verdict = checks.result()["scoring_checks"]
    assert verdict["copper_water"]["passed"]
    assert verdict["sand_water"]["passed"]
    assert not verdict["sand_added"]["passed"]
    assert verdict["sand_water"]["evidence"]["status"] == "passed"


def test_historical_ordered_prefix_remains_scorable():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        result_file(path, {"copper_added"}, policy="ordered_progress")
        score, _ = assess(path)
    assert score == 1 / len(STEP_CRITERIA)
