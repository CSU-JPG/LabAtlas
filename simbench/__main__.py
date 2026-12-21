"""Trusted simulator launcher and offline reward validation."""
import argparse
import json
import logging
import os
import signal
import time
from pathlib import Path
from threading import Event
from uuid import uuid4

from .harbor.agent_clock import CLOCK_DIRECTORY, PUBLISH_INTERVAL_S, status_path, write_status

from .client import RobotClient
from .runtime.core import Budget, Trial
from .runtime.server import RobotServer, reject_constant, unique_pairs
from .config.task_config import independent_progress, ordered_progress, task_runtime_path
from .runtime.timing import InferenceSignals, InferenceTrace, RenderMeter
from .runtime.trajectory import FILENAME
from .runtime.trial_events import FILENAME as EVENT_FILENAME, TrialEvents
from .runtime.worker import ProcessSession


def publish(path, data):
    """Write only new artifacts; avoid stale outputs or following an existing symlink."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".writing")
    with temporary.open("x", encoding="utf-8") as fh:
        try:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink()


def reward(result_path):
    with result_path.open(encoding="utf-8") as fh:
        result = json.load(fh, parse_constant=reject_constant, object_pairs_hook=unique_pairs)
    if not isinstance(result, dict) or result.get("schema") != "labatlas-trial/1":
        raise ValueError("Not a LabAtlas result")
    if result.get("termination_reason") not in {"finished", "wall_clock", "steps"}:
        raise ValueError("Trial did not yield a valid score")
    evaluation = result.get("evaluation")
    if not isinstance(evaluation, dict) or type(evaluation.get("success")) is not bool:
        raise ValueError("Missing genuine scientific success flag")
    if "scoring_checks" in evaluation:
        policy = evaluation.get("scoring_policy", "ordered_progress")
        if policy not in ("ordered_progress", "independent_progress"):
            raise ValueError("Unsupported progress policy")
        progress = independent_progress if policy == "independent_progress" else ordered_progress
        score = progress(evaluation["scoring_checks"])
        if (score == 1) != evaluation["success"]:
            raise ValueError("Trusted success disagrees with progress")
        return f"{score}\n"
    return "1\n" if evaluation["success"] else "0\n"


def serve(args):
    output = args.results_dir / "result.json"
    if output.exists() or output.is_symlink():
        raise ValueError("Results directory already contains a trial")
    if args.pid_file and (args.pid_file.exists() or args.pid_file.is_symlink()):
        raise ValueError("PID file already exists")
    if args.ready_file and (args.ready_file.exists() or args.ready_file.is_symlink()):
        raise ValueError("Ready file already exists")
    budget = Budget(args.wall_seconds, args.max_steps, args.max_images, args.resets, args.max_free_images)
    finalize, stop = Event(), Event()
    agent_start, agent_finish = Event(), Event()
    signal.signal(signal.SIGUSR1, lambda *_: finalize.set())
    signal.signal(signal.SIGUSR2, lambda *_: agent_start.set())
    signal.signal(signal.SIGHUP, lambda *_: agent_finish.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if not task_runtime_path(args.task_dir).is_file():
        raise ValueError("Trusted task directory has no simulator entry")
    trace_root = os.environ.get("LABATLAS_INFERENCE_TRACE_ROOT")
    trace_path = Path(trace_root) if trace_root else None
    inference = InferenceTrace(trace_path) if trace_path else None
    artifact_root = os.environ.get("LABATLAS_TRIAL_ARTIFACT_DIR")
    artifact_dir = Path(artifact_root) if artifact_root else None
    events = TrialEvents(artifact_dir / EVENT_FILENAME if artifact_dir else None)
    emit = events.record if artifact_dir else None
    signals = InferenceSignals(trace_path.parent / "requests.fifo", emit=emit) if trace_path else None
    meter = RenderMeter(inference=inference, signals=signals, emit=emit)

    def start_worker(seed, cancelled=None, *, episode_id=0):
        return ProcessSession(args.task_dir, seed, args.startup_timeout, args.call_timeout,
                              startup_cancelled=cancelled, render_meter=meter, episode_id=episode_id)

    trajectory_path = artifact_dir / FILENAME if artifact_dir else None
    trial = None
    wrote_result = False
    owns_pid = False
    owns_ready = False
    clock_id = uuid4().hex if CLOCK_DIRECTORY.is_dir() else None
    clock_file = status_path(CLOCK_DIRECTORY, clock_id) if clock_id else None
    next_clock_update = 0.
    try:
        trial = Trial(start_worker, args.seed, budget, reset_factory=start_worker,
                      trajectory_path=trajectory_path, render_meter=meter, emit=emit)
        with RobotServer((args.listen, args.port), trial,
                         reset_request_timeout=args.startup_timeout + args.call_timeout) as server:
            if args.pid_file:
                publish(args.pid_file, str(os.getpid()) + "\n")
                owns_pid = True
            if args.ready_file:
                ready = {"pid": os.getpid(), "port": server.server_port}
                if clock_id:
                    ready["clock_id"] = clock_id
                publish(args.ready_file, json.dumps(ready) + "\n")
                owns_ready = True
            while not stop.is_set():
                if agent_start.is_set():
                    trial.start_agent_clock()
                    agent_start.clear()
                if agent_finish.is_set():
                    trial.finish_agent_clock()
                    agent_finish.clear()
                if finalize.is_set() and not wrote_result:
                    publish(output, json.dumps(trial.finalize(), allow_nan=False, separators=(",", ":")) + "\n")
                    wrote_result = True
                if clock_file is not None and trial.agent_clock_started:
                    now = time.monotonic()
                    if now >= next_clock_update:
                        remaining = trial.status_snapshot()["remaining_time_s"]
                        try:
                            write_status(clock_file, remaining, now)
                        except OSError:
                            logging.getLogger(__name__).warning("Could not publish simulator clock status", exc_info=True)
                        next_clock_update = now + PUBLISH_INTERVAL_S
                server.handle_request()
    finally:
        if clock_file is not None:
            try:
                clock_file.unlink(missing_ok=True)
            except OSError:
                logging.getLogger(__name__).warning("Could not remove simulator clock status", exc_info=True)
        if owns_ready:
            args.ready_file.unlink(missing_ok=True)
        if owns_pid:
            args.pid_file.unlink(missing_ok=True)
        try:
            if trial is not None:
                trial.close()
        finally:
            events.close()
            if inference is not None:
                inference.close()
                signals.close()


def agent_clock(action):
    # Invoked by the host runner inside the sim service, which owns this PID file.
    if action != "status":
        pid = int(Path("/tmp/labatlas-trial/server.pid").read_text())
        if pid <= 0:
            raise ValueError("Invalid simulator PID")
        os.kill(pid, signal.SIGUSR2 if action == "start" else signal.SIGHUP)
        if action == "finish":
            return
    until = time.monotonic() + (2300 if action == "start" else 4)
    client = RobotClient("http://127.0.0.1:8080", timeout=2, use_proxy=False)
    while True:
        try:
            status = client.status()
        except TimeoutError:
            if action != "start" or time.monotonic() >= until:
                raise
            time.sleep(.1)
            continue
        if status["agent_clock_started"]:
            if action == "start" and CLOCK_DIRECTORY.is_dir():
                ready = Path("/tmp/labatlas-trial/ready.json")
                status["clock_id"] = json.loads(ready.read_text(encoding="utf-8"))["clock_id"]
            print(json.dumps(status))
            return
        if action == "status" or time.monotonic() >= until:
            raise RuntimeError("Simulator did not start the Agent clock")
        time.sleep(.05)


def main():
    p = argparse.ArgumentParser(prog="python -m simbench")
    modes = p.add_subparsers(dest="mode", required=True)
    s = modes.add_parser("serve", help="Launch trusted bridge and public robot interface")
    s.add_argument("--task-dir", type=lambda value: Path(value).resolve(), required=True)
    s.add_argument("--results-dir", type=Path, required=True)
    s.add_argument("--pid-file", type=Path)
    s.add_argument("--ready-file", type=Path)
    s.add_argument("--listen", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--wall-seconds", type=int, default=1800)
    s.add_argument("--max-steps", type=int, default=3000)
    s.add_argument("--max-images", type=int, default=100)
    s.add_argument("--max-free-images", type=int, default=0)
    s.add_argument("--resets", type=int, default=0)
    s.add_argument("--startup-timeout", type=int, default=240)
    s.add_argument("--call-timeout", type=int, default=90)
    v = modes.add_parser("verify", help="Convert a trusted valid result to Harbor scalar reward")
    v.add_argument("--result", type=Path, required=True)
    v.add_argument("--reward", type=Path, required=True)
    c = modes.add_parser("agent-clock", help="Read or signal the simulator-side Agent clock")
    c.add_argument("action", choices=("start", "status", "finish"))
    args = p.parse_args()
    if args.mode == "agent-clock":
        agent_clock(args.action)
    elif args.mode == "verify":
        try:
            publish(args.reward, reward(args.result))
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    else:
        if min(args.startup_timeout, args.call_timeout) <= 0:
            p.error("Timeouts must be positive")
        serve(args)


if __name__ == "__main__":
    main()
