"""Verify release layout, task metadata consistency, asset staging, and branding hygiene."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.prepare_assets import restore


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TASK_FILES = (
    "task.toml",
    "instruction.md",
    "environment/Dockerfile",
    "environment/docker-compose.yaml",
    "solution/solve.sh",
    "tests/test.sh",
    "tests/verify.py",
)
SKIP_SUFFIXES = {".npz", ".gif", ".png", ".jpg", ".jpeg", ".ttf", ".woff2", ".pyc", ".pyo", ".so", ".gz", ".tgz", ".zip", ".usdc", ".usd"}


class ReleaseIntegrityTests(unittest.TestCase):
    def test_atlas_tasks_match_task_directories(self):
        atlas = json.loads((ROOT / "simbench" / "config" / "atlas_tasks.json").read_text(encoding="utf-8"))
        task_dirs = sorted(p.name for p in (ROOT / "tasks").iterdir() if p.is_dir())
        self.assertEqual(len(atlas), 45)
        self.assertEqual(sorted(atlas.keys()), task_dirs)

    def test_every_task_has_required_files(self):
        for task_dir in sorted((ROOT / "tasks").iterdir()):
            if not task_dir.is_dir():
                continue
            for rel in REQUIRED_TASK_FILES:
                self.assertTrue((task_dir / rel).is_file(), f"Missing {task_dir.name}/{rel}")

    def test_no_legacy_labworld_references_remain(self):
        hits = []
        for path in ROOT.rglob("*"):
            if any(part in {".git", "__pycache__", "data", ".tools", ".runtime", "output", ".venv"} for part in path.parts) or not path.is_file():
                continue
            if path.suffix.lower() in SKIP_SUFFIXES:
                continue
            if path == Path(__file__).resolve():
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            text = raw.decode("utf-8", errors="ignore")
            if "labworld" in text.lower():
                hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [], f"Found legacy labworld references in: {hits}")

    def test_prepare_assets_stages_and_validates_scenes_and_solutions(self):
        task = "003_lever_balance"
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            assets = base / "assets"
            target = base / "code"
            scene_src = assets / "scenes" / task
            sol_src = assets / "solutions" / task
            scene_src.mkdir(parents=True)
            sol_src.mkdir(parents=True)
            (scene_src / "initial_scene.json").write_text("{}", encoding="utf-8")
            (scene_src / "initial_scene.usdc").write_bytes(b"USD")
            (sol_src / "actions.npz").write_bytes(b"NPZ")
            (target / "tasks" / task / "environment" / "sim").mkdir(parents=True)
            (target / "tasks" / task / "solution").mkdir(parents=True)

            # Check-only leaves target untouched.
            restore(assets, target, [task], verify_only=True)
            self.assertFalse((target / "tasks" / task / "environment" / "sim" / "scene").exists())
            self.assertFalse((target / "tasks" / task / "solution" / "actions.npz").exists())

            # Scenes-only stages only scene.
            restore(assets, target, [task], verify_only=False, scenes=True, solutions=False)
            self.assertTrue((target / "tasks" / task / "environment" / "sim" / "scene" / "initial_scene.usdc").is_file())
            self.assertFalse((target / "tasks" / task / "solution" / "actions.npz").exists())

            # Solutions-only stages only actions.npz.
            restore(assets, target, [task], verify_only=False, scenes=False, solutions=True)
            sol_dst = target / "tasks" / task / "solution" / "actions.npz"
            self.assertEqual(sol_dst.read_bytes(), b"NPZ")

            # Identical re-check succeeds; modified file raises FileExistsError.
            restore(assets, target, [task], verify_only=True)
            sol_dst.write_bytes(b"DIFF")
            with self.assertRaises(FileExistsError):
                restore(assets, target, [task], verify_only=True, scenes=False, solutions=True)
