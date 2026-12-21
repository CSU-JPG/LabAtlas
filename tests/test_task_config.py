"""CPU-only verification of the task config and aggregate live scoring contract."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from simbench.config.task_config import benchmark_path, load_task_config, independent_progress, ordered_progress, validate_evaluation


ROOT = Path(__file__).resolve().parents[1]
TASK = "pendulum_length_period"
TASK_DIR = ROOT / "tasks" / "005_pendulum_length_and_period"


class TaskConfigTests(unittest.TestCase):
    def test_pendulum_contract(self):
        config = load_task_config(TASK_DIR)
        self.assertEqual(config.task_id, TASK)
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.budget.max_steps, 288000)
        self.assertEqual(config.budget.max_images, 1600)
        self.assertEqual(config.budget.max_fixed_images, 1500)
        self.assertEqual(config.budget.max_free_images, 100)
        self.assertEqual(config.relative_error_tolerance, .10)
        lever = load_task_config(ROOT / "tasks" / "003_lever_balance")
        self.assertEqual(lever.relative_error_tolerance, .10)
        self.assertEqual(lever.budget.max_images, 1600)
        self.assertEqual(len(config.criteria), 9)
        self.assertEqual(config.instruction_path.name, "instruction.md")

    def fake_verdict(self, config, *failed):
        checks = {}
        reached = True
        for criterion in config.criteria:
            passed = criterion.id not in failed
            status = "passed" if passed else "failed" if reached else "blocked"
            checks[criterion.id] = {"passed": passed, "evidence": {"status": status}}
            reached = reached and passed
        return {"success": reached, "scoring_checks": checks}

    def test_scoring_policy_requires_all_boolean_criteria(self):
        cfg = load_task_config(TASK_DIR)
        first = cfg.criteria[0].id
        self.assertTrue(validate_evaluation(cfg, self.fake_verdict(cfg)))
        failed = self.fake_verdict(cfg, cfg.criteria[-1].id)
        self.assertFalse(validate_evaluation(cfg, failed))
        self.assertEqual(ordered_progress(failed["scoring_checks"]), 8 / 9)
        partial = self.fake_verdict(cfg, first)
        self.assertEqual(cfg.policy, "independent_progress")
        self.assertFalse(validate_evaluation(cfg, partial))
        self.assertEqual(independent_progress(partial["scoring_checks"]), 8 / 9)
        with self.assertRaisesRegex(ValueError, "later step passed"):
            validate_evaluation(replace(cfg, policy="ordered_progress"), partial)
        with self.assertRaisesRegex(ValueError, "does not agree"):
            validate_evaluation(cfg, dict(failed, success=True))
        failed["scoring_checks"][first]["passed"] = 0
        with self.assertRaisesRegex(ValueError, "invalid result types"):
            validate_evaluation(cfg, failed)
        del failed["scoring_checks"][first]
        with self.assertRaisesRegex(ValueError, "criterion ids"):
            validate_evaluation(cfg, failed)
        with self.assertRaisesRegex(ValueError, "does not agree"):
            validate_evaluation(replace(cfg, policy="majority"), self.fake_verdict(cfg))

    def test_invalid_manifest_and_public_prompt_paths(self):
        packaged_manifest = benchmark_path(TASK_DIR)
        valid = json.loads(packaged_manifest.read_text())
        with tempfile.TemporaryDirectory(prefix=".config-smoke-", dir=ROOT) as d:
            task = Path(d) / TASK
            manifest = task / packaged_manifest.relative_to(TASK_DIR)
            manifest.parent.mkdir(parents=True)
            prompt = task / "instruction.md"
            prompt.write_text("A public instruction")
            for edited in (dict(valid, task_id="wrong"), dict(valid, seed=True),
                           dict(valid, instruction="../instruction.md"),
                           dict(valid, budget=dict(valid["budget"], max_steps=0)),
                           dict(valid, scoring=dict(valid["scoring"], criteria=[
                               valid["scoring"]["criteria"][0]] * 2))):
                with self.subTest(edited=edited), self.assertRaises(ValueError):
                    manifest.write_text(json.dumps(edited))
                    load_task_config(task)
            for value in (.0, -0.1, 1., True, None, "10%"):
                with self.subTest(tolerance=value), self.assertRaisesRegex(ValueError, "relative_error_tolerance"):
                    edited = dict(valid, scoring=dict(valid["scoring"], relative_error_tolerance=value))
                    manifest.write_text(json.dumps(edited))
                    load_task_config(task)
            missing = dict(valid, scoring={key: value for key, value in valid["scoring"].items()
                                           if key != "relative_error_tolerance"})
            manifest.write_text(json.dumps(missing))
            with self.assertRaisesRegex(ValueError, "pendulum_length_period scoring requires"):
                load_task_config(task)
            manifest.write_text('{"seed": 1, "seed": 2}')
            with self.assertRaisesRegex(ValueError, "Duplicate benchmark"):
                load_task_config(task)
            manifest.write_text(json.dumps(valid))
            prompt.unlink()
            prompt.symlink_to(manifest)
            with self.assertRaisesRegex(ValueError, "regular size-limited"):
                load_task_config(task)


if __name__ == "__main__":
    unittest.main()
