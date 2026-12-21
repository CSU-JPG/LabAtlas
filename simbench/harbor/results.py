"""Trusted Harbor outcomes and comparable run configuration."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from uuid import UUID

from ..config.task_config import harbor_task_dir, load_task_config, source_task_dir, task_id_from_name


def read_result(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing official Harbor result: " + str(path))
    with path.open("rb") as fp:
        raw = fp.read(16_000_001)
    if len(raw) > 16_000_000:
        raise ValueError("Official Harbor result exceeds size limit.")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Expected an official Harbor result object.")
    return value


@dataclass(frozen=True)
class Outcome:
    trial: Path
    status: str
    reward: float | None = None
    reason: str | None = None


INFRA_FAILURES = {
    "ApiInternalServerError", "ApiOverloadedError", "EnvironmentStartTimeoutError",
    "HealthcheckError", "SandboxBuildFailedError", "VerifierTimeoutError",
    "DownloadVerifierDirError", "AddTestsDirError", "AgentClockUnavailableError",
}


def trial_outcome(path, result):
    exception = result["exception_info"]
    name = exception["exception_type"] if exception is not None else None
    verdict = result["verifier_result"]
    reward = verdict["rewards"]["reward"] if verdict else None
    valid_reward = type(reward) in (int, float) and 0 <= reward <= 1
    if name in (None, "AgentTimeoutError") and valid_reward:
        return Outcome(path, "scored", reward, name)

    marker = path / "verifier" / "infrastructure_error.json"
    if name in INFRA_FAILURES:
        return Outcome(path, "infra_failure", reason=name)
    trusted = path / "artifacts" / "trusted_sim" / "result.json"
    if not valid_reward and trusted.is_file() and trusted.resolve() == trusted:
        try:
            evidence = read_result(trusted)
        except (OSError, ValueError):
            evidence = {}
        if evidence.get("schema") == "labatlas-trial/1" and evidence.get("termination_reason") == "backend_error":
            return Outcome(path, "infra_failure", reason="backend_error")
    if marker.exists() and marker.resolve() == marker and not valid_reward:
        reason = read_result(marker).get("infrastructure_error")
        # The verifier also writes this for ambiguous simulation failures during an action.
        if isinstance(reason, str) and reason:
            return Outcome(path, "unscored", reason=reason)
    reason = "Official Harbor reported a trial failure: " + name if name not in (None, "AgentTimeoutError") else (
        "No trusted verifier reward in [0, 1] was recorded.")
    return Outcome(path, "unscored", reason=reason)


def job_outcomes(directory, task_paths):
    if directory.resolve() != directory:
        raise ValueError("Unexpected symlink at the official Harbor job directory.")
    job = read_result(directory / "result.json")
    try:
        identity = job["id"]
        UUID(identity)
        stats = job["stats"]
        expected = {path.resolve(): task for task, path in task_paths.items()}
        count = len(expected)
        if (job["n_total_trials"], stats["n_completed_trials"], stats["n_cancelled_trials"]) != (count, count, 0) or not job["finished_at"]:
            raise ValueError(f"Official Harbor did not complete the expected number of trials ({count}).")
        paths = sorted(directory.glob("*/result.json"))
        if len(paths) != count:
            raise ValueError(f"Expected {count} official Harbor trial results.")
        outcomes, errors = {}, 0
        for path in paths:
            if path.parent.is_symlink():
                raise ValueError("Unexpected symlink at an official Harbor trial directory.")
            result = read_result(path)
            task = expected.pop(Path(result["task_id"]["path"]).resolve(), None)
            if (task is None or result["config"]["job_id"] != identity
                    or result["trial_name"] != path.parent.name
                    or result["trial_uri"] != path.parent.as_uri()):
                raise ValueError("Official trial identity does not match this job and task.")
            outcomes[task] = trial_outcome(path.parent, result)
            errors += result["exception_info"] is not None
        if stats["n_errored_trials"] != errors:
            raise ValueError("Official job and trial error counts disagree.")
        return outcomes
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Missing or malformed official Harbor scoring fields.") from exc


def _declarations(task, binary):
    manifest_path = task / "task.toml"
    compose_path = task / "environment" / "docker-compose.yaml"
    try:
        import tomllib
        import yaml
    except ImportError:
        # The launcher also runs under the server's system Python 3.10.
        reader = ("import json,sys,tomllib,yaml;"
                  "print(json.dumps([tomllib.load(open(sys.argv[1],'rb')),yaml.safe_load(open(sys.argv[2]))]))")
        python = binary.with_name("python")
        return json.loads(subprocess.check_output(
            [str(python), "-I", "-B", "-c", reader, str(manifest_path), str(compose_path)],
            text=True, timeout=10,
        ))
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    return manifest, compose


def _content_id(groups):
    fingerprint = hashlib.blake2b(digest_size=16)
    for root, paths in groups:
        for item in sorted(paths):
            files = sorted(item.rglob("*")) if item.is_dir() else [item]
            for path in files:
                relative = path.relative_to(root)
                if (not path.is_file() or path.is_symlink() or "__pycache__" in relative.parts
                        or (item.name == "simbench" and any(part.startswith(".") for part in relative.parts[1:]))
                        or path.name.startswith("test_") or path.suffix == ".pyc"):
                    continue
                fingerprint.update(str(relative).encode() + b"\0")
                with path.open("rb") as stream:
                    content = hashlib.blake2b(digest_size=16)
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        content.update(block)
                fingerprint.update(content.digest())
    return fingerprint.hexdigest()


PROJECT_ROOT = '${LABATLAS_HARBOR_ROOT:?set approved Harbor root}'
INPUT_ROOT = '${LABATLAS_HARBOR_INPUTS:-${LABATLAS_HARBOR_ROOT:?set approved Harbor root}}'


def compose_task_mounts(text, canonical):
    """Resolve the task binds in private reference copies created before numbering."""
    name = canonical.name
    stable = task_id_from_name(name)
    old = f"{PROJECT_ROOT}/tasks/{stable}"
    new = f"{PROJECT_ROOT}/tasks/{name}"
    return text.replace(f'{old}"', f'{new}"').replace(f"{old}/", f"{new}/")


def _source_inputs(root, task, compose):
    names = [
        volume["source"].replace(INPUT_ROOT, str(root)).replace(PROJECT_ROOT, str(root))
        for volume in compose["services"]["sim"].get("volumes", [])
        if isinstance(volume, dict) and volume.get("target", "").startswith("/opt/labatlas-source/")
    ]
    if not names:
        return []
    source = source_task_dir(root.parent, task.name)
    paths = sorted({Path(name).resolve() for name in names})
    if any(not path.is_relative_to(source) or not path.exists() for path in paths):
        raise ValueError(f"Missing or unexpected source-task mount for {task.name}.")
    return paths


def _runtime_inputs(root):
    return [root / "simbench", root / "docker" / "agent" / "seccomp.json"]


def _task_inputs(task, *, include_solution=True):
    return [path for path in task.iterdir()
            if not path.name.startswith(".") and (include_solution or path.name != "solution")]


def _input_groups(root, task, compose, *, include_solution=True):
    sim_task = harbor_task_dir(root, task.name)
    groups = [(root, _runtime_inputs(root)), (task, _task_inputs(task, include_solution=include_solution))]
    if sources := _source_inputs(root, task, compose):
        groups.append((source_task_dir(root.parent, task.name), sources))
    if sim_task != task:
        groups.append((sim_task, _task_inputs(sim_task, include_solution=False)))
    return groups


def freeze_inputs(root, snapshot, tasks, references, binary):
    """Copy the job's code and declared source mounts before any trial starts."""
    def copy(path, destination, *, runtime=False):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise ValueError(f"Evaluation input is a symlink: {path}")
        if path.is_dir():
            patterns = ("__pycache__", "*.pyc", ".*") if runtime else ("__pycache__", "*.pyc")
            shutil.copytree(path, destination, dirs_exist_ok=True, symlinks=True,
                            ignore=shutil.ignore_patterns(*patterns))
            if any(item.is_symlink() for item in destination.rglob("*")):
                raise ValueError(f"Evaluation inputs contain a symlink: {path}")
        else:
            shutil.copy2(path, destination)

    for path in _runtime_inputs(root):
        copy(path, snapshot / path.relative_to(root), runtime=path.name == "simbench")
    staged_tasks = {task: snapshot / task.parent.name / task.name for task in tasks.values()}
    frozen_references = {
        label: staged_tasks[path] if path in staged_tasks
        else snapshot.parent / "reference" / label / path.name
        for label, path in references.items()
    }
    pairs = [(task, staged, task in references.values()) for task, staged in staged_tasks.items()]
    pairs.extend((path, frozen_references[label], True)
                 for label, path in references.items() if path not in staged_tasks)
    mounts, declarations = set(), []
    for source, staged, include_solution in pairs:
        if source.is_symlink():
            raise ValueError(f"Evaluation input is a symlink: {source}")
        for path in _task_inputs(source, include_solution=include_solution):
            copy(path, staged / path.name)
        _, compose = _declarations(staged, binary)
        declarations.append((source, staged, compose, include_solution))
        mounts.update(_source_inputs(root, source, compose))
    for path in sorted(mounts):
        copy(path, snapshot.parent / path.relative_to(root.parent))
    for source, staged, compose, include_solution in declarations:
        live = _input_groups(root, source, compose, include_solution=include_solution)
        frozen = _input_groups(snapshot, staged, compose, include_solution=include_solution)
        if _content_id(live) != _content_id(frozen):
            raise ValueError(f"Evaluation inputs changed while preparing {source.name}.")
    for _, staged, _, _ in declarations:
        path = staged / "environment" / "docker-compose.yaml"
        canonical = harbor_task_dir(snapshot, staged.name)
        lines = compose_task_mounts(path.read_text(), canonical).splitlines(keepends=True)
        # Keep the prebuilt shader cache on the project mount. All task inputs use the snapshot.
        path.write_text("".join(line if "/.tools/" in line else line.replace(PROJECT_ROOT, INPUT_ROOT)
                               for line in lines))
        _, frozen_compose = _declarations(staged, binary)
        _source_inputs(snapshot, staged, frozen_compose)
        if (canonical / "environment" / "sim").is_dir():
            task_mount = canonical.relative_to(snapshot).as_posix()
            expected = {f"{INPUT_ROOT}/{task_mount}/{relative}"
                        for relative in ("environment/sim", "instruction.md")}
            sim_binds = frozen_compose["services"]["sim"].get("volumes", [])
            actual = {mount.get("source") for mount in sim_binds
                      if isinstance(mount, dict) and mount.get("read_only") is True}
            if not expected <= actual:
                raise ValueError(f"Packaged task inputs must be mounted read-only: {canonical.name}")
    return frozen_references


def effective_config(root, task, binary, *, harbor_version, agent, model, agent_version, env, gateway_host=None, auth=None, reasoning_effort=None):
    config = load_task_config(harbor_task_dir(root, task.name))
    manifest, compose = _declarations(task, binary)
    sim = compose["services"]["sim"]
    groups = _input_groups(root, task, compose)
    return {
        "task_id": config.task_id,
        "task_content_id": _content_id(groups),
        "seed": config.seed,
        "harbor_version": harbor_version,
        "agent": agent,
        "agent_version": agent_version,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "auth": auth,
        "model_gateway_host": gateway_host,
        "budget": asdict(config.budget),
        "agent_timeout_sec": config.budget.wall_seconds,
        "agent_timeout_excludes": "simulator_rendering_outside_inference",
        "scoring": {"policy": config.policy, "relative_error_tolerance": config.relative_error_tolerance,
                    "criteria": [item.id for item in config.criteria]},
        "resources": {
            "agent": {key: manifest["environment"].get(key) for key in ("cpus", "memory_mb", "storage_mb")},
            "simulator": {**{key: sim.get(key) for key in ("cpus", "mem_limit", "image")},
                          "gpu_device": env.get("LABATLAS_GPU_DEVICE")},
        },
        "network": {phase: manifest[phase].get("network_mode", manifest["environment"]["network_mode"])
                    for phase in ("agent", "verifier")},
        "record_video": env.get("LABATLAS_RECORD_VIDEO") == "1",
    }


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
