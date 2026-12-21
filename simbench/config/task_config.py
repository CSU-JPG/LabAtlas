"""Strict per-task benchmark settings and trusted verdict contract (stdlib only)."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

from ..runtime.core import Budget, number


SCORING_POLICIES = ("all_required", "ordered_progress", "independent_progress")


@dataclass(frozen=True)
class ScoringCriterion:
    id: str
    description: str


@dataclass(frozen=True)
class AbsoluteErrorTolerance:
    plus_minus: float
    unit: str


@dataclass(frozen=True)
class TaskConfig:
    task_id: str
    seed: int
    instruction_path: Path
    budget: Budget
    policy: str
    criteria: tuple[ScoringCriterion, ...]
    relative_error_tolerance: float | None = None
    absolute_error_tolerance: AbsoluteErrorTolerance | None = None

    def absolute_tolerance_in(self, unit):
        tolerance = self.absolute_error_tolerance
        if tolerance is None or tolerance.unit != unit:
            raise ValueError(f"{self.task_id} requires scoring.absolute_error_tolerance in {unit}")
        return tolerance.plus_minus

    def relative_tolerance_for(self, target):
        if self.relative_error_tolerance is None:
            raise ValueError(f"{self.task_id} requires scoring.relative_error_tolerance")
        return abs(target) * self.relative_error_tolerance


def _exact_dict(value, keys, error):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(error)


def _unique_json(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate benchmark config field: " + key)
        fields[key] = value
    return fields


def _non_json_number(value):
    raise ValueError("Nonfinite number in benchmark config")


def _id(value):
    return isinstance(value, str) and re.fullmatch("[a-z][a-z0-9_]{1,63}", value) is not None


def _regular_task_file(directory, filename, max_size):
    path = directory / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_size:
        raise ValueError(f"{filename} must be a regular size-limited file in the task directory")
    return path


_ATLAS = json.loads(Path(__file__).with_name("atlas_tasks.json").read_text(encoding="utf-8"))
_ATLAS_DIRS = {item["task_id"]: folder for folder, item in _ATLAS.items()}


def task_id_from_name(name):
    """Get the stable task ID from a task name with an optional source number."""
    if name in _ATLAS:
        return _ATLAS[name]["task_id"]
    match = re.fullmatch(r"(?:[0-9]{3}_)?([a-z][a-z0-9_]{1,63})", name)
    if match is None:
        raise ValueError(f"Invalid LabAtlas task name: {name!r}.")
    return match[1]


def source_task_dir(project_root, name, *, folder="tasks"):
    """Find a task directory by its stable ID or exact numbered name."""
    task_id = task_id_from_name(name)
    tasks = project_root / folder
    atlas_dir = _ATLAS_DIRS.get(task_id)
    if atlas_dir and (tasks / atlas_dir).is_dir() and name in (task_id, atlas_dir):
        return tasks / atlas_dir
    numbered = list(tasks.glob(f"[0-9][0-9][0-9]_{task_id}"))
    if len(numbered) > 1:
        raise ValueError(f"Multiple LabAtlas task directories for {task_id}.")
    directory = numbered[0] if numbered else tasks / task_id
    if name != task_id and name != directory.name:
        raise ValueError(f"No LabAtlas task directory named {name}.")
    return directory


def harbor_task_dir(root, name):
    return source_task_dir(root, name)


def task_runtime_path(directory):
    sim = directory / "environment" / "sim"
    return sim / "runtime.py" if sim.is_dir() else directory / "harbor_bridge.py"


def benchmark_path(directory):
    sim = directory / "environment" / "sim"
    return sim / "benchmark.json" if sim.is_dir() else directory / "benchmark.json"


def load_task_config(task_dir) -> TaskConfig:
    supplied = Path(task_dir)
    if supplied.is_symlink() or not supplied.is_dir():
        raise ValueError("Benchmark task path must be a directory, not a symlink")
    directory = supplied.resolve()
    manifest = _regular_task_file(directory, benchmark_path(directory).relative_to(directory), 65_536)
    document = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique_json,
                          parse_constant=_non_json_number)
    _exact_dict(document, ("schema_version", "task_id", "seed", "instruction", "budget", "scoring"),
                "Unexpected benchmark config fields")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("Unsupported benchmark config schema_version")
    task_id = document["task_id"]
    if not _id(task_id) or task_id != task_id_from_name(directory.name):
        raise ValueError("Benchmark task_id must match its directory name without the source number")
    seed = document["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Benchmark seed must be an unsigned 32-bit integer")
    if document["instruction"] != "instruction.md":
        raise ValueError("Benchmark instruction must name instruction.md in the task directory")
    instruction_path = _regular_task_file(directory, "instruction.md", 65_536)
    if not instruction_path.read_text(encoding="utf-8").strip():
        raise ValueError("Benchmark instruction file is empty")
    budget_fields = document["budget"]
    required_budget = {"wall_seconds", "max_steps", "max_images", "resets"}
    if (type(budget_fields) is not dict or not required_budget <= budget_fields.keys()
            or budget_fields.keys() - required_budget - {"max_free_images"}):
        raise ValueError("Unexpected trial budget fields")
    budget = Budget(**budget_fields)
    scoring = document["scoring"]
    required = {"policy", "criteria"}
    if (type(scoring) is not dict or not required <= scoring.keys()
            or scoring.keys() - required - {"relative_error_tolerance", "absolute_error_tolerance"}):
        raise ValueError("Unexpected trusted scoring policy fields")
    tolerance = scoring.get("relative_error_tolerance")
    if "relative_error_tolerance" in scoring and (
        type(tolerance) not in (int, float) or not 0 < tolerance < 1
    ):
        raise ValueError("relative_error_tolerance must be a number between zero and one")
    if task_id in ("pendulum_length_period", "lever_balance") and tolerance is None:
        raise ValueError(f"{task_id} scoring requires relative_error_tolerance")
    absolute = None
    if "absolute_error_tolerance" in scoring:
        raw_absolute = scoring["absolute_error_tolerance"]
        _exact_dict(raw_absolute, ("plus_minus", "unit"),
                    "absolute_error_tolerance requires plus_minus and unit")
        value, unit = raw_absolute["plus_minus"], raw_absolute["unit"]
        if not number(value) or value < 0 or not isinstance(unit, str) or not unit.strip():
            raise ValueError("absolute_error_tolerance requires a nonnegative number and a unit")
        absolute = AbsoluteErrorTolerance(value, unit)
    policy, raw_criteria = scoring["policy"], scoring["criteria"]
    if policy not in SCORING_POLICIES or not isinstance(raw_criteria, list) or not 1 <= len(raw_criteria) <= 32:
        raise ValueError("Scoring requires a supported policy and a nonempty criteria list")
    seen = set()
    criteria = []
    for entry in raw_criteria:
        _exact_dict(entry, ("id", "description"), "Unexpected criterion fields")
        criterion_id, description = entry["id"], entry["description"]
        if not _id(criterion_id) or criterion_id in seen:
            raise ValueError("Each scoring criterion needs a unique valid id")
        if not isinstance(description, str) or not description.strip() or len(description) > 1000:
            raise ValueError("Each scoring criterion needs a short nonempty description")
        seen.add(criterion_id)
        criteria.append(ScoringCriterion(criterion_id, description))
    return TaskConfig(task_id, seed, instruction_path, budget, policy, tuple(criteria), tolerance, absolute)


def ordered_progress(checks) -> float:
    """Return the fraction of consecutive physical steps supported by the verdict."""
    if not isinstance(checks, dict) or not checks:
        raise ValueError("Ordered progress needs nonempty scoring checks")
    completed = 0
    for index, check in enumerate(checks.values()):
        _exact_dict(check, ("passed", "evidence"), "Trusted criterion result must contain passed and evidence")
        if type(check["passed"]) is not bool or type(check["evidence"]) is not dict:
            raise ValueError("Trusted criterion has invalid result types")
        if check["passed"] and completed != index:
            raise ValueError("A later step passed after an incomplete step")
        status = "passed" if check["passed"] else "failed" if completed == index else "blocked"
        if check["evidence"].get("status") != status:
            raise ValueError("Step status disagrees with the physical verdict")
        completed += check["passed"]
    return completed / len(checks)


def independent_progress(checks) -> float:
    """Return the fraction of passed criteria, allowing a later eligible step to pass."""
    if not isinstance(checks, dict) or not checks:
        raise ValueError("Independent progress needs nonempty scoring checks")
    completed = 0
    for check in checks.values():
        _exact_dict(check, ("passed", "evidence"), "Trusted criterion result must contain passed and evidence")
        if type(check["passed"]) is not bool or type(check["evidence"]) is not dict:
            raise ValueError("Trusted criterion has invalid result types")
        statuses = ("passed",) if check["passed"] else ("failed", "blocked")
        if check["evidence"].get("status") not in statuses:
            raise ValueError("Step status disagrees with the physical verdict")
        completed += check["passed"]
    return completed / len(checks)


def validate_evaluation(config: TaskConfig, evaluation) -> bool:
    """Reject inconsistent or incomplete trusted evidence instead of scoring it as a task failure."""
    if type(evaluation) is not dict or type(evaluation.get("success")) is not bool:
        raise ValueError("Trusted task evaluation needs a boolean success")
    checks = evaluation.get("scoring_checks")
    _exact_dict(checks, (c.id for c in config.criteria), "Trusted criterion ids do not match the task config")
    for check in checks.values():
        _exact_dict(check, ("passed", "evidence"), "Trusted criterion result must contain passed and evidence")
        if type(check["passed"]) is not bool or type(check["evidence"]) is not dict:
            raise ValueError("Trusted criterion has invalid result types")
    passed = all(check["passed"] for check in checks.values())
    if config.policy not in SCORING_POLICIES or passed != evaluation["success"]:
        raise ValueError("Trusted success does not agree with the task scoring policy")
    if config.policy == "ordered_progress":
        if tuple(checks) != tuple(c.id for c in config.criteria):
            raise ValueError("Trusted criterion order does not match the task config")
        ordered_progress(checks)
    elif config.policy == "independent_progress":
        if evaluation.get("scoring_policy", config.policy) != config.policy:
            raise ValueError("Trusted scoring policy does not match the task config")
        independent_progress(checks)
    return passed
