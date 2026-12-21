"""Separate bounded trusted verdict from the potentially long control journal."""
from pathlib import Path
import json
import sys


def write_json(path, data, newline=False):
    with path.open("x", encoding="utf-8") as handle:
        if newline:
            for row in data:
                handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        else:
            handle.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def main(source, artifact_dir, task_id):
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 512 * 1024**2:
        raise ValueError("Trusted raw record missing or oversized")
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema") != "labatlas-trial/1" or data.get("task_id") != task_id:
        raise ValueError("Trusted raw record has the wrong identity")
    journal = data.pop("journal", None)
    usage = data.get("usage", {})
    steps, resets = usage.get("physics_steps"), usage.get("resets")
    if (not isinstance(journal, list) or type(steps) is not int or type(resets) is not int
            or steps < 0 or resets < 0 or len(journal) > steps + resets + 1):
        raise ValueError("Missing or oversized trusted control journal")
    write_json(artifact_dir / "control.jsonl", journal, newline=True)
    write_json(artifact_dir / "result.json", data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
