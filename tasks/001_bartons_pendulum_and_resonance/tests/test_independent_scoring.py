"""Check independent progress results and legacy reward compatibility."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

TASK = Path(__file__).resolve().parents[1]
HARBOR = TASK.parents[1]
sys.path[:0] = [str(TASK / "environment/sim"), str(HARBOR)]
import types

import numpy as np

model = types.ModuleType("model")
model.__path__ = [str(TASK / "environment/sim/model")]
judge = types.ModuleType("model.judge")
judge.ContactReadback = object
judge.PATH = "/World/Experiment"
sys.modules["model"] = model
sys.modules["model.judge"] = judge

from scoring import Checks, IDS
from verify import assess, STEP_CRITERIA


class ProgressScoringTests(unittest.TestCase):
    def result_file(self, root, passed, policy="independent_progress", legacy=False):
        checks = {}
        for key in STEP_CRITERIA:
            is_passed = key in passed
            status = "passed" if is_passed else "failed"
            if legacy and not is_passed and key in STEP_CRITERIA[1:]:
                status = "blocked"
            checks[key] = {"passed": is_passed, "evidence": {"status": status}}
        evaluation = {"success": all(check["passed"] for check in checks.values()),
                      "scoring_checks": checks}
        if policy is not None:
            evaluation["scoring_policy"] = policy
        source = root / "result.json"
        source.write_text(json.dumps({
            "schema": "labatlas-trial/1", "task_id": "barton_pendulum", "seed": 88,
            "termination_reason": "finished", "evaluation": evaluation,
        }))
        return source

    def test_later_criterion_scores_without_prefix(self):
        with TemporaryDirectory() as directory:
            source = self.result_file(Path(directory), {"release_driver"})
            score, checks = assess(source, Path(directory) / "missing-report.json")
        self.assertEqual(score, 1 / len(IDS))
        self.assertTrue(checks["release_driver"]["passed"])
        self.assertEqual(checks["mount_same_marker"]["evidence"]["status"], "failed")

    def test_observe_scores_second_marker_without_first_marker(self):
        class Apparatus:
            driver = 0
            velocity = np.zeros((1, 3))
            centers = np.zeros((1, 3))
            angles = np.zeros(1)
            names = ["Same", "Short"]
            rotation = {}

            def read(self):
                pass

        class Markers:
            def measure(self, name, _contact):
                return {"mounted": name == "ShortTag"}

        class Contact:
            contacts = {}

            def object_load(self, _name):
                return 0.

        checks = Checks.__new__(Checks)
        checks.hz = 1
        checks.robot = object()
        checks.p = Apparatus()
        checks.markers = Markers()
        checks.contact = Contact()
        checks.rule = {
            "maximum_release_speed_m_s": .1, "contact_threshold_n": .1,
            "rest_vertical_tolerance_m": .004, "settle_s": 2.5,
            "minimum_path_clearance_m": .01,
        }
        checks.driver_rest_y = 0.
        checks.start_y = np.array([-1., 1.])
        checks.weight_half_size = np.ones(3)
        checks.window = (3, 14)
        checks.completed = {}
        checks.latest = {}
        checks.mount_ticks = {"SameTag": 0, "ShortTag": 0}
        checks.rest_z = None
        checks.settle_ticks = 0
        checks.grasp_ticks = 0
        checks.was_driver_held = False
        checks.release_candidate = None
        checks.release_ticks = 0
        checks.release = None
        checks.active_release_tick = None
        checks.samples = 0
        checks.extrema = None

        checks.observe(1)
        verdict = checks.result()["scoring_checks"]
        self.assertFalse(verdict["mount_same_marker"]["passed"])
        self.assertTrue(verdict["mount_short_marker"]["passed"])

    def test_old_ordered_result_keeps_prefix_reward(self):
        with TemporaryDirectory() as directory:
            source = self.result_file(Path(directory), {"mount_same_marker"}, policy=None, legacy=True)
            score, _ = assess(source, Path(directory) / "missing-report.json")
        self.assertEqual(score, 1 / len(IDS))

    def test_new_result_never_marks_a_criterion_blocked(self):
        checks = Checks.__new__(Checks)
        checks.completed = {}
        checks.latest = {}
        checks.hz = 480
        checks.record("release_driver", True, 480, release_at_s=.5)
        verdict = checks.result()
        self.assertEqual(verdict["scoring_policy"], "independent_progress")
        self.assertTrue(verdict["scoring_checks"]["release_driver"]["passed"])
        self.assertTrue(all(row["evidence"]["status"] != "blocked"
                            for row in verdict["scoring_checks"].values()))


if __name__ == "__main__":
    unittest.main()
