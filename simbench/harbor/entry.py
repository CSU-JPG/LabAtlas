"""Run the official, pinned Harbor CLI for a LabAtlas Docker trial."""
import argparse
from datetime import date, datetime
import json
import signal
import stat
from uuid import uuid4
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from .agent_clock import CLOCK_DIRECTORY, HOST_CLOCK_DIR
from .agents import CODEX_TOOL_SETTINGS
from .results import compose_task_mounts, effective_config, freeze_inputs, job_outcomes, read_result, write_report
from ..config.task_config import benchmark_path, harbor_task_dir, load_task_config, task_id_from_name, validate_evaluation
from ..runtime.trajectory import ARCHIVE_FILENAME, FILENAME

PIN = "0.23.0"
ROOT = Path(__file__).resolve().parents[2]
BUNDLED_HARBOR = ROOT / ".tools" / f"harbor-{PIN}" / "venv" / "bin" / "harbor"
CODEX = "simbench.harbor.agent:LabAtlasCodex"
MODEL_AGENTS = ("codex",)
ORACLE = "simbench.harbor.agent:LabAtlasOracle"
ORACLE_SIM_DIR = "/opt/labatlas-oracle"
ORACLE_SIM_SOLVE = "simulator_solve.sh"
CODEX_VERSION = "0.171.0"
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
_PUBLIC_MODEL_SETTINGS = (
    ("--auth", "LABATLAS_AUTH"),
    ("--model-gateway", "LABATLAS_MODEL_GATEWAY"),
    ("--credential-file", "LABATLAS_AUTH_JSON"),
)


def task_directory(task, task_dir=None):
    if re.fullmatch(r"[0-9]{3}", task):
        manifests = sorted((ROOT / "tasks").glob(f"{task}_*/task.toml"))
        if len(manifests) != 1:
            raise ValueError(f"Expected one Harbor task with number {task}, found {len(manifests)}.")
        task = manifests[0].parent.name
    task_id = task_id_from_name(task)
    directory = task_dir or harbor_task_dir(ROOT, task)
    if directory.is_symlink() or not (directory / "task.toml").is_file():
        raise ValueError(f"No official Harbor task manifest under tasks/{task}/.")
    if load_task_config(directory).task_id != task_id:
        raise ValueError(f"Task ID for {directory.name} does not match {task}.")
    return directory


def command(binary, task, agent, model, *, task_dir=None):
    directory = task_directory(task, task_dir)
    argv = [str(binary), "run", "-p", str(directory), "-e", "docker",
            "-n", "1", "-a", {"nop": "nop", "oracle": ORACLE, "codex": CODEX}[agent]]
    if agent == "codex":
        if not model or not re.fullmatch(r"openai/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", model):
            raise ValueError("Codex requires --model openai/<explicit-model-id>.")
        argv += ["-m", model]
    elif model:
        raise ValueError("--model requires a model agent.")
    if agent == "oracle":
        argv += ["--ak", f"task_dir={directory}"]
    return argv


def cli_environment():
    # Create an environment without ambient credentials or proxies.
    remove = {"OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_HOME", "CODEX_ACCESS_TOKEN",
              "OPENAI_ACCESS_TOKEN", "CHATGPT_ACCESS_TOKEN", "CODEX_AUTH_JSON_PATH",
              "CODEX_FORCE_AUTH_JSON", "OPENAI_BASE_URL", "OPENAI_API_BASE", "LABATLAS_REASONING_EFFORT"}
    remove.update(variable for _, variable in _PUBLIC_MODEL_SETTINGS)
    remove.add(HOST_CLOCK_DIR)
    env = {key: value for key, value in os.environ.items()
           if key not in remove and not key.lower().endswith("_proxy")}
    env["HARBOR_TELEMETRY"] = "0"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["LABATLAS_HARBOR_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def native_codex_config(auth):
    config = {
        "web_search": "disabled",
        "forced_login_method": "api" if auth == "api-key" else "chatgpt",
        "cli_auth_credentials_store": "file",
        "shell_environment_policy": {"exclude": ["OPENAI_API_KEY", "CODEX_API_KEY"]},
    }
    for setting in CODEX_TOOL_SETTINGS:
        key = setting.removesuffix("=false")
        table = config
        *parents, leaf = key.split(".")
        for part in parents:
            table = table.setdefault(part, {})
        table[leaf] = False
    return config


def model_connection_inputs(args, *, require_https=False):
    if not args.model_gateway or not args.credential_file:
        raise ValueError("A model agent requires --model-gateway and --credential-file.")
    gateway = urlsplit(args.model_gateway)
    if (gateway.scheme not in {"http", "https"} or not gateway.hostname or gateway.username is not None
            or gateway.password is not None or gateway.query or gateway.fragment):
        raise ValueError("Use an HTTP(S) model gateway URL without embedded credentials or parameters.")
    if require_https and gateway.scheme != "https":
        raise ValueError("This authentication mode requires an HTTPS model gateway.")
    credential = args.credential_file.resolve(strict=True)
    meta = credential.stat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid() or meta.st_mode & 0o077:
        raise ValueError("Model credentials must be in a file owned by the launcher user with mode 0600 or stricter.")
    return gateway, credential


def native_connection(argv, env, args):
    gateway, credential = model_connection_inputs(args, require_https=args.auth == "subscription")
    env.update(OPENAI_BASE_URL=args.model_gateway, CODEX_AUTH_JSON_PATH=str(credential))
    config = native_codex_config(args.auth)
    if args.reasoning_effort:
        argv.extend(["--ak", f"reasoning_effort={args.reasoning_effort}"])
    if args.auth == "subscription" and gateway.hostname != "chatgpt.com":
        config["chatgpt_base_url"] = args.model_gateway
    argv.extend(["--allow-agent-host", gateway.hostname, "--ak", f"version={CODEX_VERSION}",
                 "--ak", "config=" + json.dumps(config)])
    return gateway.hostname


def publication_directory(task, agent, model, reasoning_effort=None):
    base = ROOT / "output" / "harbor" / task
    if agent == "oracle":
        return base / "expert"
    model_name = model.split("/", 1)[1] if agent == "codex" else model.replace("/", "_")
    suffix = f"-{reasoning_effort}" if reasoning_effort else ""
    return base / "standard" / f"{agent}_{model_name}{suffix}"


def unique_job(jobs):
    if jobs.resolve() != jobs:
        raise ValueError("The Harbor jobs directory must not traverse a symlink.")
    return jobs / ("labatlas-" + uuid4().hex)


def reserve_output_run(base):
    if base.resolve() != base:
        raise ValueError("The publication directory must not traverse a symlink.")
    base.mkdir(parents=True, exist_ok=True)
    zone = ZoneInfo("Asia/Shanghai")
    date_format = "%Y-%m-%d_%H-%M-%S"
    directory = base / datetime.now(zone).strftime(date_format)
    while True:
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            directory = base / datetime.now(zone).strftime(date_format + ".%f")


def verified_trial(directory, task, *, task_dir=None):
    outcome = job_outcomes(directory, {task: task_dir or task_directory(task)})[task]
    if outcome.status != "scored":
        raise ValueError(outcome.reason)
    return outcome.trial, outcome.reward


def publish_agent_output(trial, destination, reward, *, configuration=None):
    verifier = trial / "verifier"
    score = read_result(verifier / "reward.json").get("reward")
    if type(score) not in (int, float) or not 0 <= score <= 1 or score != reward:
        raise ValueError("Verifier reward disagrees with the official Harbor result.")
    report = {"reward": reward, "scoring_checks": read_result(verifier / "scoring_evidence.json")}

    sim = trial / "artifacts" / "trusted_sim"
    trusted = read_result(sim / "result.json") if (sim / "result.json").exists() else {}
    official = read_result(trial / "result.json") if (trial / "result.json").exists() else {}
    agent = official.get("agent_result") or {}
    if configuration is not None:
        if (trusted.get("task_id") != configuration["task_id"] or trusted.get("seed") != configuration["seed"]
                or trusted.get("budget") != configuration.get("budget")):
            raise ValueError("Trusted report does not match the task configuration.")
        agent_info = official.get("agent_info") or {}
        report["effective_config"] = {
            **configuration,
            "agent_version": agent_info.get("version") or configuration["agent_version"],
            "model_info": agent_info.get("model_info"),
        }
    report["completed"] = reward == 1
    trial_config = official.get("config") or {}
    agent_config = trial_config.get("agent") or {}
    agent_name = agent_config.get("name") or agent_config.get("import_path")
    agent_name = {CODEX: "codex", ORACLE: "oracle"}.get(agent_name, agent_name)
    report["trial"] = {
        "job_id": trial_config.get("job_id"),
        "trial_name": trial.name,
        "task_id": trusted.get("task_id"),
        "seed": trusted.get("seed"),
        "agent": agent_name,
        "model": agent_config.get("model_name"),
        "termination_reason": trusted.get("termination_reason"),
        "budget": trusted.get("budget"),
        "scoring_limits": (trusted.get("evaluation") or {}).get("limits", {}),
        "simulator_usage": trusted.get("usage", {}),
        "agent_usage": {key: agent[key] for key in (
            "n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd",
        ) if type(agent.get(key)) in (int, float)},
    }
    episodes = [(int(match[1]), path) for path in sim.glob("episode-*.mp4")
                if (match := re.fullmatch(r"episode-([0-9]+)\.mp4", path.name))]
    videos = [path for _, path in sorted(episodes)] or sorted(sim.glob("trial-*.mp4"))
    video = (trusted.get("evaluation") or {}).get("video", {"status": "unreported"})
    if video.get("status") in ("saved", "truncated") and video.get("artifact") not in {p.name for p in videos}:
        video = {**video, "reported_status": video["status"], "status": "missing"}
    files = [sim / "control.jsonl", *videos]
    log_name = {"oracle": "oracle.txt", "claude-code": "claude-code.txt",
                "antigravity-cli": "antigravity-stream.jsonl"}.get(agent_name, "codex.txt")
    log = trial / "agent" / log_name
    has_log = log.exists() or log.is_symlink()
    if has_log:
        files.append(log)
    report["artifacts"] = {
        "recording": video,
        "videos": [path.name for path in videos],
        "agent_log": {"status": "saved", "path": log.name} if has_log else {"status": "missing"},
    }

    trajectory = trusted.get("trajectory")
    if trajectory is not None:
        if not isinstance(trajectory, dict) or trajectory.get("artifact") not in (ARCHIVE_FILENAME, FILENAME, None):
            raise ValueError("Invalid trusted trajectory metadata.")
        if trajectory.get("artifact"):
            files.append(sim / trajectory["artifact"])
        report["artifacts"]["trajectory"] = {key: value for key, value in trajectory.items()
                                             if key != "raw_artifact"}

    if destination.resolve() != destination or destination.exists():
        raise ValueError("Refusing to replace a published job directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".publish-") as scratch:
        staged = Path(scratch) / "result"
        staged.mkdir()
        write_report(staged / "scoring_evidence.json", report)
        for source in files:
            if source.resolve() != source or not source.is_file():
                raise ValueError(f"Missing or unsafe publication artifact: {source}")
            with source.open("rb") as original, (staged / source.name).open("xb") as copy:
                shutil.copyfileobj(original, copy)
        staged.rename(destination)


def flatten_codex_sessions(trial):
    agent = trial / "agent"
    sessions = agent / "sessions"
    if trial.is_symlink() or agent.is_symlink() or sessions.is_symlink() or not sessions.is_dir():
        return

    def date_directories(parent, digits):
        return [path for path in parent.iterdir()
                if re.fullmatch("[0-9]" * digits, path.name) and not path.is_symlink() and path.is_dir()]

    for year in date_directories(sessions, 4):
        for month in date_directories(year, 2):
            for day in date_directories(month, 2):
                name = f"{year.name}-{month.name}-{day.name}"
                try:
                    date.fromisoformat(name)
                except ValueError:
                    continue
                destination = sessions / name
                if destination.exists() or destination.is_symlink():
                    print(f"LabAtlas Harbor: kept {day} because {destination} already exists.",
                          file=sys.stderr)
                    continue
                day.rename(destination)
            if not any(month.iterdir()):
                month.rmdir()
        if not any(year.iterdir()):
            year.rmdir()


def simulator_clock_overlay(directory):
    # The launcher owns the private job directory. The simulator's mapped UID
    # can publish its status here. Only the trusted sim service gets this mount.
    clock_dir = directory / "agent-clock"
    clock_dir.mkdir()
    clock_dir.chmod(0o1777)
    overlay = directory / "agent-clock.compose.json"
    overlay.write_text(json.dumps({"services": {"sim": {
        "volumes": [{"type": "bind", "source": str(clock_dir), "target": str(CLOCK_DIRECTORY),
                     "bind": {"create_host_path": False}}],
    }}}), encoding="utf-8")
    return clock_dir


def oracle_sim_command(argv, env):
    if ORACLE not in argv:
        return argv
    solution = Path(argv[argv.index("-p") + 1]) / "solution"
    if not (solution / ORACLE_SIM_SOLVE).is_file():
        return argv

    snapshot = Path(env["LABATLAS_HARBOR_INPUTS"]).parent
    if not solution.resolve().is_relative_to(snapshot):
        raise ValueError("Simulator-side Oracle solution must be a frozen trial input.")
    overlay = snapshot / f"oracle-simulator-{uuid4().hex}.json"
    overlay.write_text(json.dumps({"services": {"sim": {"volumes": [{
        "type": "bind", "source": str(solution), "target": ORACLE_SIM_DIR,
        "read_only": True, "bind": {"create_host_path": False},
    }]}}}), encoding="utf-8")
    return [*argv, "--extra-docker-compose", str(overlay)]


def run_job(argv, env, directory):
    if clock_dir := env.get(HOST_CLOCK_DIR):
        overlay = Path(clock_dir).parent / "agent-clock.compose.json"
        argv = [*argv, "--extra-docker-compose", str(overlay)]
    if directory.exists() or directory.is_symlink():
        raise ValueError("Refusing to reuse a Harbor job directory.")
    argv = oracle_sim_command(argv, env)
    # Stay in the foreground process group so terminal SIGINT reaches Harbor.
    # Forward directed SIGTERM, allowing Harbor to run its own cleanup.
    pending_termination = []
    proc = None
    def terminate(_signal, _frame):
        pending_termination.append(True)
        if proc is not None and proc.poll() is None:
            proc.terminate()
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        with subprocess.Popen(argv + ["--jobs-dir", str(directory.parent), "--job-name", directory.name],
                              cwd=ROOT, env=env) as child:
            proc = child
            if pending_termination and proc.poll() is None:
                proc.terminate()
            try:
                status = proc.wait()
            except KeyboardInterrupt:
                proc.wait()
                return 130
            if pending_termination:
                return 143
    finally:
        signal.signal(signal.SIGTERM, previous)

    if status == 0 and CODEX in argv:
        # Harbor has already collected the native logs and generated the ATIF trajectory.
        try:
            for trial in directory.iterdir():
                flatten_codex_sessions(trial)
        except OSError as exc:
            print(f"LabAtlas Harbor: could not flatten Codex session directories: {exc}", file=sys.stderr)
    return status if status >= 0 else 128 - status


def private_task(path, task):
    directory = path.resolve(strict=True)
    private = ROOT / ".runtime" / "harbor"
    if (not directory.is_relative_to(private) or directory.name not in (task, harbor_task_dir(ROOT, task).name)
            or not (directory / "solution" / "solve.sh").is_file()):
        raise ValueError("Use a private task copy in .runtime/harbor with the same task ID and solution/solve.sh.")
    return directory


def suite_tasks(selected):
    names = selected or sorted(p.parent.name for p in (ROOT / "tasks").glob("*/task.toml")
                               if p.is_file())
    paths = sorted(task_directory(name) for name in names)
    tasks = {task_id_from_name(path.name): path for path in paths}
    if not tasks or len(tasks) != len(paths):
        raise ValueError("Select a nonempty set of distinct suite tasks.")
    return tasks


def run_suite(argv, env, run, tasks, get_configuration, retries):
    def launch(command_line, directory, selected):
        print(f"Official Harbor job: {directory}", flush=True)
        status = run_job(command_line, env, directory)
        return status, job_outcomes(directory, selected) if not status else {}

    configurations = {task: get_configuration(path) for task, path in tasks.items()}
    path_option = argv.index("-p") + 1
    dataset = list(argv)
    dataset[path_option] = str(next(iter(tasks.values())).parent)
    for directory in tasks.values():
        dataset.extend(["-i", directory.name])
    raw = run / "harbor"
    status, outcomes = launch(dataset, raw, tasks)
    if status:
        return status
    attempts, scores = {}, []
    published = run / "published"
    published.mkdir()
    publication_errors = 0
    for task, path in tasks.items():
        outcome = outcomes[task]
        attempts[task] = records = []
        for attempt in range(1, retries + 2):
            record = {"trial": str(outcome.trial.relative_to(run)), "status": outcome.status,
                      "termination": outcome.reason, "reward": outcome.reward}
            records.append(record)
            if outcome.status != "infra_failure" or attempt > retries:
                break
            if get_configuration(path) != configurations[task]:
                record["retry_skipped"] = "Configuration changed after the initial attempt."
                break
            retry = run / "retries" / task / str(attempt)
            retry.parent.mkdir(parents=True, exist_ok=True)
            retry_argv = list(argv)
            retry_argv[path_option] = str(path)
            status, repeated = launch(retry_argv, retry, {task: path})
            if status:
                records.append({"job": str(retry.relative_to(run)), "status": "unscored", "exit_code": status})
                if status in (130, 143):
                    write_report(published / "summary.json", {"status": "interrupted", "attempts": attempts})
                    return status
                break
            outcome = repeated[task]
        if outcome.status == "scored":
            dest = published / outcome.trial.name
            scores.append(outcome.reward)
            try:
                publish_agent_output(outcome.trial, dest, outcome.reward, configuration=configurations[task])
                record["published"] = str(dest.relative_to(run))
            except (OSError, ValueError) as exc:
                record["publication_error"] = str(exc)
                publication_errors += 1
    complete_batch = len(scores) == len(tasks)
    summary = {
        "requested_tasks": len(tasks),
        "scored_trials": len(scores),
        "publication_errors": publication_errors,
        "complete_trials": sum(score == 1 for score in scores),
        "completion_rate": sum(score == 1 for score in scores) / len(tasks) if complete_batch else None,
        "mean_progress": sum(scores) / len(tasks) if complete_batch else None,
        "infra_failure_attempts": sum(item["status"] == "infra_failure" for rows in attempts.values() for item in rows),
        "unscored_tasks": [task for task, rows in attempts.items() if rows[-1]["status"] != "scored"],
        "effective_configurations": configurations,
        "attempts": attempts,
    }
    write_report(published / "summary.json", summary)
    print(f"Published results: {published}")
    return 0 if complete_batch and not publication_errors else 2


def validate_task(binary, env, run, task, full, partial, partial_passed, *, canonical=None):
    canonical = canonical or task_directory(task)
    config = load_task_config(canonical)
    total = len(config.criteria)
    action_cases = (("nop", "nop", canonical, 0), ("oracle", "oracle", full, total),
                    ("partial", "oracle", partial, partial_passed))
    raw = run / "harbor"
    raw.mkdir()
    cases = {}
    for label, agent, private, expected_steps in action_cases:
        expected = int(expected_steps == total) if config.policy == "all_required" else expected_steps / total
        directory = raw / label
        print(f"Official Harbor job: {directory}", flush=True)
        status = run_job(command(binary, task, agent, None, task_dir=private), env, directory)
        if status in (130, 143):
            return status
        case = {"expected_steps": expected_steps, "expected_reward": expected, "reward": None, "passed": False}
        cases[label] = case
        try:
            if status:
                raise ValueError(f"Harbor exited with status {status}.")
            outcome = job_outcomes(directory, {task: private})[task]
            if outcome.status != "scored" or outcome.reason is not None:
                raise ValueError(outcome.reason)
            score = read_result(outcome.trial / "verifier" / "reward.json").get("reward")
            if type(score) not in (int, float) or score != outcome.reward:
                raise ValueError("Verifier reward disagrees with the official Harbor result.")
            checks = read_result(outcome.trial / "verifier" / "scoring_evidence.json")
            validate_evaluation(config, {"success": score == 1, "scoring_checks": checks})
            steps = sum(check["passed"] for check in checks.values())
            case.update(reward=score, completed_steps=steps, passed=score == expected and steps == expected_steps,
                        trial=str(outcome.trial.relative_to(run)))
        except (OSError, ValueError) as exc:
            case["error"] = str(exc)
    passed = all(case["passed"] for case in cases.values())
    write_report(run / "validation.json", {"task_id": task, "passed": passed, "cases": cases})
    print(f"Validation results: {run / 'validation.json'}")
    return 0 if passed else 2


def public_main(command_name, argv):
    parser = argparse.ArgumentParser(prog=f"labatlas {command_name}", description="Evaluate LabAtlas tasks.")
    parser.add_argument("-t", "--task", required=True, help="Three-digit task number, task name, or all")
    parser.add_argument("--standard", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-a", "--agent", choices=(*MODEL_AGENTS, "oracle"),
                        help="Defaults to codex, or oracle when --model oracle is used")
    parser.add_argument("-m", "--model", help="Provider model ID, or oracle for expert replay")
    parser.add_argument("-r", "--reasoning-effort", choices=REASONING_EFFORTS, help="Required for Codex")
    args = parser.parse_args(argv)
    forwarded = ["--harbor-bin", str(BUNDLED_HARBOR), "--task", args.task]
    if command_name == "check":
        forwarded.append("--check")
    agent = args.agent or ("oracle" if args.model == "oracle" else "codex")
    if agent == "oracle":
        if args.model not in (None, "oracle"):
            parser.error("--agent oracle accepts no model or --model oracle.")
        if args.reasoning_effort is not None:
            parser.error("--reasoning-effort is only available for model agents.")
        return main([*forwarded, "--agent", "oracle"])
    if not args.model or args.model == "oracle":
        parser.error(f"--agent {agent} requires an explicit --model.")
    if args.reasoning_effort is None:
        parser.error("--reasoning-effort is required for Codex models.")

    forwarded.extend(["--agent", agent, "--model", args.model,
                      "--reasoning-effort", args.reasoning_effort])
    for flag, variable in _PUBLIC_MODEL_SETTINGS:
        value = os.environ.get(variable)
        if value:
            forwarded.extend([flag, value])
    return main(forwarded)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", required=True,
                        help="Task number or name; repeat for a subset, or use all")
    parser.add_argument("--validate", action="store_true", help="Run nop, full Oracle, and partial Oracle without a model")
    parser.add_argument("--infra-retries", type=int, help="Additional suite attempts for infrastructure failures (default: 1)")
    parser.add_argument("--partial-task-dir", type=Path, help="Private Oracle task copy that executes a prefix")
    parser.add_argument("--partial-passed", type=int, help="Expected number of consecutive checks in the partial case")
    parser.add_argument("-a", "--agent", choices=("nop", "oracle", *MODEL_AGENTS), default="nop")
    parser.add_argument("--oracle-task-dir", type=Path, help="Private task copy with solution/solve.sh for Oracle (optional for packaged tasks)")
    parser.add_argument("-m", "--model")
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS)
    parser.add_argument("--auth", choices=("api-key", "subscription"))
    parser.add_argument("--model-gateway", help="Trial's approved model API base URL")
    parser.add_argument("--credential-file", type=Path, help="Private trial auth.json for Codex")
    parser.add_argument("--harbor-bin", default=None)
    parser.add_argument("--check", action="store_true", help="Check task and pinned CLI; never start a trial, prompt, or login.")
    return run_selected(parser.parse_args(argv))


def run_oracle_batch(args, tasks):
    status = 0
    for path in tasks.values():
        result = run_selected(argparse.Namespace(**{**vars(args), "task": [path.name]}))
        if result in (130, 143):
            return result
        if result:
            status = result
    return status


def run_selected(args):
    try:
        binary = shutil.which(args.harbor_bin) if args.harbor_bin else (
            str(BUNDLED_HARBOR) if os.access(BUNDLED_HARBOR, os.X_OK) else shutil.which("harbor"))
        if not binary:
            raise ValueError("Official Harbor 0.23.0 not found; stage the pinned CLI or supply --harbor-bin.")
        binary = Path(binary).resolve()
        private_run = args.agent == "oracle" or args.validate
        if args.oracle_task_dir is not None and not private_run:
            raise ValueError("--oracle-task-dir requires Oracle or validation.")
        selected = args.task
        all_tasks = selected == ["all"]
        if "all" in selected and not all_tasks:
            raise ValueError("Use --task all on its own.")
        if (not all_tasks and private_run and len(selected) != 1
                or all_tasks and (args.validate or args.oracle_task_dir is not None)):
            raise ValueError("Validation and private Oracle copies require exactly one task.")
        if not args.validate and (args.partial_task_dir is not None or args.partial_passed is not None):
            raise ValueError("Partial Oracle options require --validate.")
        if args.agent == "codex":
            args.auth = args.auth or "api-key"
        elif args.auth not in (None, "api-key") or args.credential_file or args.model_gateway or args.reasoning_effort:
            raise ValueError("Authentication, model gateway and effort options require a model agent.")
        batch = all_tasks or len(selected) > 1
        task_dir = None
        if batch:
            tasks = suite_tasks(None if all_tasks else selected)
            if args.infra_retries is not None and args.infra_retries < 0:
                raise ValueError("--infra-retries cannot be negative.")
            argv = command(binary, next(iter(tasks)), args.agent, args.model)
            if args.agent == "oracle":
                if args.infra_retries is not None:
                    raise ValueError("--infra-retries is only available for model and diagnostic batches.")
                for path in tasks.values():
                    if not (path / "solution" / "solve.sh").is_file():
                        raise ValueError(f"No packaged solution for {path.name}.")
                if not args.check:
                    return run_oracle_batch(args, tasks)
                publication = None
            elif args.agent in MODEL_AGENTS:
                publication = publication_directory("suite", args.agent, args.model, args.reasoning_effort)
            else:
                publication = ROOT / ".runtime" / "harbor" / "suites" / args.agent
        else:
            if args.infra_retries is not None:
                raise ValueError("--infra-retries applies to batch runs.")
            canonical_task = task_directory(selected[0])
            task = task_id_from_name(canonical_task.name)
            if private_run:
                if args.oracle_task_dir is not None:
                    task_dir = private_task(args.oracle_task_dir, task)
                elif (canonical_task / "solution" / "solve.sh").is_file():
                    task_dir = canonical_task
                else:
                    raise ValueError("--oracle-task-dir is required when the task has no packaged solution.")
            if args.validate:
                if args.agent != "nop" or args.partial_task_dir is None or args.partial_passed is None:
                    raise ValueError("Validation requires the default agent, --partial-task-dir, and --partial-passed.")
                partial = private_task(args.partial_task_dir, task)
                if partial == task_dir:
                    raise ValueError("Use distinct private task copies for full and partial validation.")
                config = load_task_config(canonical_task)
                if not 0 < args.partial_passed < len(config.criteria):
                    raise ValueError("--partial-passed must be between zero and the total checks.")
                for copy in (task_dir, partial):
                    command(binary, task, "oracle", None, task_dir=copy)
                    manifest = benchmark_path(canonical_task).relative_to(canonical_task)
                    for name in (manifest, "instruction.md", "task.toml", "tests/verify.py"):
                        if (copy / name).read_bytes() != (canonical_task / name).read_bytes():
                            raise ValueError(f"Validation task copy has stale {name}: {copy}")
                    compose = Path("environment/docker-compose.yaml")
                    if compose_task_mounts((copy / compose).read_text(), canonical_task) != (canonical_task / compose).read_text():
                        raise ValueError(f"Validation task copy has stale {compose}: {copy}")
            argv = command(binary, task, args.agent, args.model, task_dir=None if args.validate else task_dir)
            publication = (publication_directory(canonical_task.name, args.agent, args.model, args.reasoning_effort)
                           if args.agent in (*MODEL_AGENTS, "oracle") else None)
        env = cli_environment()
        result = subprocess.run([argv[0], "--version"], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=30)
        if result.returncode or not re.search(r"(?<![\w.])0\.23\.0(?![\w.+-])", result.stdout + result.stderr):
            raise ValueError("Expected official Harbor CLI version " + PIN + ".")
        if args.check:
            print("Harbor " + PIN + " task/CLI check passed. No container, login, or model started.")
            print("Still unverified by --check: Docker/Compose daemon, staged image availability, "
                  "GPU/RTX simulator, and actual Harbor verifier/artifact collection.")
            if batch:
                print("Selected tasks: " + ", ".join(path.name for path in tasks.values()))
            if publication is not None:
                print(f"Publication directory: {publication}")
            if args.agent == "codex":
                print("Native Harbor Codex requires an approved model gateway and a private trial auth.json.")
            return 0
        gateway_host = native_connection(argv, env, args) if args.agent == "codex" else None
        resources = subprocess.run(
            [str(ROOT / "docker" / "preflight.sh"), "run-egress"], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=60,
        )
        if resources.returncode:
            raise ValueError(resources.stderr.strip() or "Docker resource preflight failed.")
        scratch = ROOT / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        canonical = tasks if batch else {task: canonical_task}
        references = {"oracle": task_dir} if private_run else {}
        if args.validate:
            references["partial"] = partial
        with TemporaryDirectory(dir=scratch, prefix="inputs-") as directory:
            directory = Path(directory)
            frozen = directory / "harbor"
            references = freeze_inputs(ROOT, frozen, canonical, references, binary)
            tasks = {name: frozen / path.parent.name / path.name for name, path in canonical.items()}
            env.update(LABATLAS_HARBOR_INPUTS=str(frozen), PYTHONPATH=str(frozen))
            if args.validate or args.agent in (*MODEL_AGENTS, "oracle"):
                env[HOST_CLOCK_DIR] = str(simulator_clock_overlay(directory))
            if args.validate:
                base = scratch / "validation" / task
                env["LABATLAS_RECORD_VIDEO"] = "0"
                return validate_task(binary, env, reserve_output_run(base), task, references["oracle"],
                                     references["partial"], args.partial_passed, canonical=tasks[task])
            if publication is not None:
                env.setdefault("LABATLAS_RECORD_VIDEO", "1")
            if args.agent in MODEL_AGENTS:
                env["LABATLAS_PREWARM_RGBD"] = "1"
                env["LABATLAS_INFERENCE_TRACE_ROOT"] = "/run/labatlas-inference/trace"

            def get_configuration(path):
                return effective_config(frozen, path, binary, harbor_version=PIN, agent=args.agent,
                                        model=args.model, agent_version=CODEX_VERSION if args.agent == "codex" else None,
                                        env=env, auth=args.auth if gateway_host else None, gateway_host=gateway_host,
                                        reasoning_effort=args.reasoning_effort)

            if batch:
                retries = 1 if args.infra_retries is None else args.infra_retries
                return run_suite(argv, env, reserve_output_run(publication), tasks, get_configuration, retries)

            task_dir = references.get("oracle", tasks[task])
            if args.agent == "oracle":
                argv = command(binary, task, args.agent, args.model, task_dir=task_dir)
            else:
                argv[argv.index("-p") + 1] = str(task_dir)
            if publication is None:
                directory = unique_job(scratch / "jobs")
            else:
                configuration = get_configuration(task_dir)
                directory = reserve_output_run(publication) / "harbor"
            print(f"Official Harbor job: {directory}", flush=True)
            status = run_job(argv, env, directory)
            if status:
                return status
            trial, reward = verified_trial(directory, task, task_dir=task_dir)
            if publication is not None:
                destination = directory.parent / "published"
                publish_agent_output(trial, destination, reward, configuration=configuration)
                print(f"Published results: {destination}")
            print(f"Official Harbor verifier reward: {reward} ({directory})")
            return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"LabAtlas Harbor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
