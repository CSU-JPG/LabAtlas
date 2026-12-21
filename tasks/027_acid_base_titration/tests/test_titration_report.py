"""CPU regression tests for the independent report and physical-progress gate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from verify import STEP_CRITERIA, assess


class TitrationReportTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.source = Path(scratch.name) / "result.json"
        self.report = Path(scratch.name) / "titration_report.json"
        self.write_physics(6)

    def write_physics(self, completed, termination="finished", later=()):
        checks = {}
        for i, criterion in enumerate(STEP_CRITERIA):
            passed = i < completed or i in later
            status = "passed" if passed else "failed"
            checks[criterion] = {"passed": passed, "evidence": {"status": status}}
        checks[STEP_CRITERIA[-1]]["evidence"].update(
            initial_reading_ml=0.25, final_reading_ml=5.25, titrant_ml=5.0,
        )
        self.source.write_text(json.dumps({
            "schema": "labatlas-trial/1", "task_id": "acid_base_titration", "seed": 42,
            "termination_reason": termination, "evaluation": {
                "success": all(entry["passed"] for entry in checks.values()),
                "scoring_policy": "independent_progress", "scoring_checks": checks,
            },
        }))

    def test_relative_concentration_boundaries(self):
        # Both nominal and reported 5.00 mL yield exactly 0.100 mol/L.
        for value, passed in (("0.090", True), ("0.110", True),
                              ("0.0899999999999999999", False), ("0.1100000000000000001", False)):
            with self.subTest(concentration=value):
                self.report.write_text('{"base_delivered_ml":5.00,"acid_concentration_mol_l":' + value + '}')
                score, _ = assess(self.source, self.report)
                self.assertEqual(score, 1 if passed else 5 / 6)

    def test_invalid_reports_do_not_discard_physical_progress(self):
        for payload in (None, "{", '{}', '{"base_delivered_ml":true,"acid_concentration_mol_l":0.1}',
                        '{"base_delivered_ml":5,"acid_concentration_mol_l":NaN}'):
            with self.subTest(payload=payload):
                if payload is not None:
                    self.report.write_text(payload)
                score, checks = assess(self.source, self.report)
                final = checks[STEP_CRITERIA[-1]]["evidence"]
                self.assertEqual((score, final["status"], final["physical_status"]), (5 / 6, "failed", "passed"))

    def test_calibrated_volume_boundaries(self):
        for volume, concentration, passed in (
            ("4.5", "0.09", True), ("5.5", "0.11", True),
            ("4.499999999999999999", "0.09", False), ("5.500000000000000001", "0.11", False),
        ):
            with self.subTest(volume=volume):
                self.report.write_text('{"base_delivered_ml":' + volume
                                       + ',"acid_concentration_mol_l":' + concentration + '}')
                score, _ = assess(self.source, self.report)
                self.assertEqual(score, 1 if passed else 5 / 6)

    def test_consistent_arithmetic_cannot_replace_a_valid_reading(self):
        self.report.write_text('{"base_delivered_ml":2,"acid_concentration_mol_l":0.040}')
        score, checks = assess(self.source, self.report)
        evidence = checks[STEP_CRITERIA[-1]]["evidence"]
        self.assertEqual(score, 5 / 6)
        self.assertEqual(evidence["physical_status"], "passed")
        self.assertTrue(evidence["report"]["arithmetic_passed"])
        self.assertEqual(evidence["report"]["measurement_status"], "failed")

    def test_values_within_their_limits_still_require_valid_calculation(self):
        self.report.write_text('{"base_delivered_ml":4.5,"acid_concentration_mol_l":0.11}')
        score, checks = assess(self.source, self.report)
        report = checks[STEP_CRITERIA[-1]]["evidence"]["report"]
        self.assertEqual(score, 5 / 6)
        self.assertFalse(report["arithmetic_passed"])
        self.assertEqual(report["measurement_status"], "passed")

    def test_independent_later_progress_counts_for_credit(self):
        self.write_physics(0, later=(4,))
        score, checks = assess(self.source, self.report)
        self.assertEqual(score, 1 / 6)
        self.assertTrue(checks[STEP_CRITERIA[4]]["passed"])
        self.assertEqual(checks[STEP_CRITERIA[4]]["evidence"]["status"], "passed")
        self.assertEqual(checks[STEP_CRITERIA[0]]["evidence"]["status"], "failed")

    def test_legacy_ordered_verdict_keeps_prefix_credit(self):
        self.write_physics(2)
        result = json.loads(self.source.read_text())
        result["evaluation"].pop("scoring_policy")
        for criterion in STEP_CRITERIA[2:]:
            result["evaluation"]["scoring_checks"][criterion]["evidence"]["status"] = "blocked"
        self.source.write_text(json.dumps(result))
        score, _ = assess(self.source, self.report)
        self.assertEqual(score, 2 / 6)

    def test_partial_and_unscorable_physics(self):
        self.write_physics(3)
        score, checks = assess(self.source, self.report)
        self.assertEqual(score, .5)
        self.assertEqual(checks[STEP_CRITERIA[-1]]["evidence"]["status"], "failed")
        self.write_physics(0, termination="backend_error")
        with self.assertRaises(ValueError):
            assess(self.source, self.report)


if __name__ == "__main__":
    unittest.main()
