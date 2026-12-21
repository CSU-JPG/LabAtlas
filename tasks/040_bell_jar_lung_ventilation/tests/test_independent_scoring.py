"""Check independent bell-jar progress and compatibility with older results."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest

import numpy as np

TASK = Path(__file__).resolve().parents[1]
HARBOR = TASK.parents[1]
sys.path[:0] = [str(TASK / "environment/sim"), str(HARBOR)]

apparatus = types.ModuleType("model.apparatus")
apparatus.BELL = "/World/Experiment/Bell"
apparatus.LOOP = "/World/Experiment/Loop"
robot = types.ModuleType("model.robot")
robot.ARM = "/World/Robot"
sys.modules["model.apparatus"] = apparatus
sys.modules["model.robot"] = robot

from model.judge import CRITERIA, Judge
from verify import assess, STEP_CRITERIA


class Contacts:
    events = []

    def __init__(self):
        self.loop = .2
        self.jacks = .2

    def force(self, first, second):
        if first == "/World/Robot/Hand/" and second == "/World/Experiment/Loop":
            return self.loop
        if first == "/World/Experiment/Bell" and second.endswith("Jack/TopPlate"):
            return self.jacks
        return 0.


class IndependentScoringTests(unittest.TestCase):
    def test_draw_scores_when_engage_dwell_was_not_completed(self):
        config = {"apparatus": {
            "min_contact_n": .1, "stroke_m": .037,
            "end_tolerance_m": .001, "observation_s": 2.,
        }}
        dt = 1 / 240
        judge = Judge(config, np.zeros(3), dt, .0037)
        bell = np.eye(4)
        contacts = Contacts()
        tip = np.array([.1, 0., 0.])
        for step in range(20):
            judge.sample(step * dt, bell, .037, 1., contacts, tip, 0.)

        checks = judge.result()["scoring_checks"]
        self.assertFalse(checks["engage_loop"]["passed"])
        self.assertTrue(checks["draw_diaphragm"]["passed"])
        self.assertEqual(judge.result()["scoring_policy"], "independent_progress")
        self.assertTrue(all(row["evidence"]["status"] != "blocked" for row in checks.values()))

    def test_verifier_counts_later_independent_progress(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            checks = {
                key: {"passed": key == "draw_diaphragm",
                      "evidence": {"status": "passed" if key == "draw_diaphragm" else "failed",
                                   "sim_time_s": 1.}}
                for key in STEP_CRITERIA
            }
            path.write_text(json.dumps({
                "schema": "labatlas-trial/1", "task_id": "bell_jar_lung_ventilation",
                "seed": 78, "termination_reason": "finished",
                "evaluation": {"success": False, "scoring_policy": "independent_progress",
                               "scoring_checks": checks},
            }))
            score, graded = assess(path)
        self.assertEqual(score, 1 / len(CRITERIA))
        self.assertTrue(graded["draw_diaphragm"]["passed"])

    def test_old_ordered_results_remain_scorable(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            checks = {
                key: {"passed": False, "evidence": {"status": "blocked"}}
                for key in STEP_CRITERIA
            }
            checks["engage_loop"] = {"passed": True, "evidence": {"status": "passed"}}
            path.write_text(json.dumps({
                "schema": "labatlas-trial/1", "task_id": "bell_jar_lung_ventilation",
                "seed": 78, "termination_reason": "finished",
                "evaluation": {"success": False, "scoring_checks": checks},
            }))
            score, _ = assess(path)
        self.assertEqual(score, 1 / len(CRITERIA))


if __name__ == "__main__":
    unittest.main()
