"""Restore frozen LabAtlas scenes and expert trajectories into tasks/."""

import argparse
import filecmp
import json
from pathlib import Path
import shutil
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def _validate_scene_files(folder):
    json_path = folder / "initial_scene.json"
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid scene JSON: {json_path}") from exc
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Invalid scene JSON: {json_path}")
    usdc_path = folder / "initial_scene.usdc"
    try:
        with usdc_path.open("rb") as fh:
            header = fh.read(8)
    except OSError as exc:
        raise ValueError(f"Invalid or empty USDC scene: {usdc_path}") from exc
    if header != b"PXR-USDC":
        raise ValueError(f"Invalid or empty USDC scene: {usdc_path}")


def _validate_solution_file(source):
    try:
        with zipfile.ZipFile(source, "r") as zf:
            has_array = any(info.filename.endswith(".npy") and info.file_size > 0 for info in zf.infolist())
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"Invalid or empty NPZ trajectory: {source}") from exc
    if not has_array:
        raise ValueError(f"Invalid or empty NPZ trajectory: {source}")


def _restore_scene(scenes_root, target, name, verify_only):
    folder = scenes_root / name
    dest = target / "tasks" / name / "environment" / "sim" / "scene"
    if not folder.is_dir() or folder.is_symlink() or not all(
        (folder / f).is_file() for f in ("initial_scene.json", "initial_scene.usdc")
    ):
        raise ValueError(f"Incomplete scene: {folder}")
    _validate_scene_files(folder)
    files = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Expected a standalone file: {path}")
        if path.is_file():
            files[path.relative_to(folder)] = path
    if dest.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {dest}")
    if dest.exists():
        for rel, path in files.items():
            other = dest / rel
            if not other.is_file() or not filecmp.cmp(path, other, shallow=False):
                raise FileExistsError(f"Existing scene differs: {other}")
    elif not verify_only:
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / "scene"
            shutil.copytree(folder, staging)
            staging.rename(dest)


def _restore_solution(solutions_root, target, name, verify_only):
    source = solutions_root / name / "actions.npz"
    dest = target / "tasks" / name / "solution" / "actions.npz"
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Missing expert trajectory: {source}")
    _validate_solution_file(source)
    if dest.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {dest}")
    if dest.exists():
        if not dest.is_file() or not filecmp.cmp(source, dest, shallow=False):
            raise FileExistsError(f"Existing expert trajectory differs: {dest}")
    elif not verify_only:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".actions-", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            shutil.copyfile(source, tmp_path)
            tmp_path.replace(dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def restore(assets_root, target, names, verify_only, *, scenes=True, solutions=True):
    assets_root = assets_root.resolve(strict=True)
    if not assets_root.is_dir():
        raise ValueError(f"Missing assets directory: {assets_root}")
    scenes_root = assets_root / "scenes"
    solutions_root = assets_root / "solutions"
    if scenes and not scenes_root.is_dir():
        raise ValueError(f"Missing scenes directory: {scenes_root}")
    if solutions and not solutions_root.is_dir():
        raise ValueError(f"Missing solutions directory: {solutions_root}")
    for name in names:
        if scenes:
            _restore_scene(scenes_root, target, name, verify_only)
        if solutions:
            _restore_solution(solutions_root, target, name, verify_only)
    parts = []
    if scenes:
        parts.append(f"{len(names)} scenes")
    if solutions:
        parts.append(f"{len(names)} expert solutions")
    summary = " and ".join(parts)
    print(f"Verified {summary}." if verify_only else f"Ready: {summary}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="?", type=Path, default=ROOT / "data", help="Path to downloaded assets containing scenes/ and solutions/ (default: ./data)")
    parser.add_argument("--check", action="store_true", help="Check inputs without installing assets")
    parser.add_argument("--task", help="One three-digit paper ID. Default: all tasks")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scenes-only", action="store_true", help="Stage only frozen scenes")
    mode.add_argument("--solutions-only", action="store_true", help="Stage only expert actions.npz trajectories")
    args = parser.parse_args()
    atlas = json.loads((ROOT / "simbench" / "config" / "atlas_tasks.json").read_text(encoding="utf-8"))
    selected = [key for key, info in atlas.items() if args.task is None or args.task == info["id"]]
    if not selected:
        parser.error("Unknown paper ID")
    restore(
        args.assets,
        ROOT,
        selected,
        args.check,
        scenes=not args.solutions_only,
        solutions=not args.scenes_only,
    )
