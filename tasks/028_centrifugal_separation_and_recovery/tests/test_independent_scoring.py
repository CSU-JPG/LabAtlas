"""Check independent progress and old verdict compatibility."""
import json
from pathlib import Path
import sys
import types
from tempfile import TemporaryDirectory
import unittest

TASK = Path(__file__).resolve().parents[1]
HARBOR = TASK.parents[1]
sys.path[:0] = [str(TASK / "environment/sim"), str(HARBOR)]

model = types.ModuleType("model")
model.__path__ = [str(TASK / "environment/sim/model")]
apparatus = types.ModuleType("model.apparatus")
apparatus.BASE = "/World/Experiment"
sys.modules["model"] = model
sys.modules["model.apparatus"] = apparatus

simbench = types.ModuleType("simbench")
simbench.__path__ = [str(HARBOR / "simbench")]
simbench_config = types.ModuleType("simbench.config")
simbench_config.__path__ = [str(HARBOR / "simbench" / "config")]
task_config = types.ModuleType("simbench.config.task_config")
task_config.load_task_config = lambda _path: None
sys.modules["simbench"] = simbench
sys.modules["simbench.config"] = simbench_config
sys.modules["simbench.config.task_config"] = task_config

from scoring import Checks, STEPS
from verify import assess


class IndependentScoringTests(unittest.TestCase):
    def test_later_criterion_can_score_without_prefix(self):
        checks = Checks.__new__(Checks)
        checks.hz = 24
        checks.timers = {key: 0 for key in STEPS}
        checks.completed = {}
        checks.latest = {key: {} for key in STEPS}
        checks.record("dispense", True, 0., 10., {"waste_transfer_ml": 5.})
        verdict = checks.result()["scoring_checks"]
        self.assertFalse(verdict["tare_balance"]["passed"])
        self.assertTrue(verdict["dispense"]["passed"])
        self.assertEqual(verdict["dispense"]["evidence"]["status"], "passed")
        self.assertTrue(all(row["evidence"]["status"] != "blocked" for row in verdict.values()))

    def test_verifier_scores_independent_later_progress(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            checks = {
                key: {"passed": key == "close_lid",
                      "evidence": {"status": "passed" if key == "close_lid" else "failed",
                                   "sim_time_s": 2.}}
                for key in STEPS
            }
            path.write_text(json.dumps({
                "schema": "labatlas-trial/1", "task_id": "centrifugal_separation",
                "seed": 42, "termination_reason": "finished",
                "evaluation": {"success": False, "scoring_policy": "independent_progress",
                               "scoring_checks": checks},
            }))
            score, graded = assess(path)
        self.assertEqual(score, 1 / len(STEPS))
        self.assertTrue(graded["close_lid"]["passed"])

    def test_old_ordered_result_keeps_prefix_credit(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            checks = {
                key: {"passed": False, "evidence": {"status": "blocked"}}
                for key in STEPS
            }
            checks[STEPS[0]] = {"passed": True, "evidence": {"status": "passed"}}
            path.write_text(json.dumps({
                "schema": "labatlas-trial/1", "task_id": "centrifugal_separation",
                "seed": 42, "termination_reason": "finished",
                "evaluation": {"success": False, "scoring_checks": checks},
            }))
            score, _ = assess(path)
        self.assertEqual(score, 1 / len(STEPS))


if __name__ == "__main__":
    unittest.main()
