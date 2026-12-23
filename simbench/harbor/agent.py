"""Official Harbor adapters for LabAtlas Oracle and Codex trials."""
import asyncio
import json
import logging
import os
import sys
from math import isfinite
from pathlib import Path
from shlex import join, quote
from time import monotonic

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.codex import Codex
from harbor.agents.oracle import OracleAgent
from harbor.models.trial.paths import TrialPaths
from harbor.trial.errors import AgentTimeoutError

from .agent_clock import HOST_CLOCK_DIR, MAX_STATUS_AGE_S, read_status, status_path
from .container_agent import CODEX_BINARY, CODEX_HOME, CODEX_SECRETS, INFERENCE_TIMING, WORKSPACE, guard_flags

from .entry import ORACLE_SIM_DIR, ORACLE_SIM_SOLVE


_REQUEST_SIGNAL = INFERENCE_TIMING / "requests.fifo"
_REQUEST_HOOK = "/opt/labatlas/model_clock_hook.py"
_REQUEST_HOOK_COMMAND = f"python3 -B {_REQUEST_HOOK} {_REQUEST_SIGNAL}"
_REQUEST_HOOK_CONFIG = "".join(
    f'[[hooks.{event}]]\n[[hooks.{event}.hooks]]\ntype = "command"\n'
    f'command = "{_REQUEST_HOOK_COMMAND}"\ntimeout = 5\n'
    for event in ("PreModelRequest", "PostModelRequest")
)


class AgentClockUnavailableError(RuntimeError):
    """The simulator clock stayed unavailable across transient retries."""


async def _simulator_clock(environment, action):
    for attempt in range(3):
        try:
            result = await environment.service_exec(
                f"/isaac-sim/python.sh -B -m simbench agent-clock {action}", service="sim",
                timeout_sec=2300 if action == "start" else 10,
            )
            if result.return_code:
                raise RuntimeError(result.stderr or result.stdout or "Clock command returned no status")
            if action == "finish":
                return None
            status = json.loads(result.stdout)
            remaining = status["remaining_time_s"]
            if type(remaining) not in (int, float) or not isfinite(remaining) or remaining < 0:
                raise ValueError("Clock did not return a numeric remaining time")
            return status
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            if attempt == 2:
                raise AgentClockUnavailableError(f"Simulator Agent clock {action} failed: {exc}") from exc
            await asyncio.sleep(.25 * (attempt + 1))


async def _run_with_clock(run, instruction, environment, context):
    initial = await _simulator_clock(environment, "start")

    async def watch():
        clock_dir = os.environ.get(HOST_CLOCK_DIR)
        clock_file = None
        if clock_dir:
            try:
                clock_file = status_path(clock_dir, initial.get("clock_id"))
            except ValueError as exc:
                raise AgentClockUnavailableError(str(exc)) from exc
        remaining = initial["remaining_time_s"]
        last_update = monotonic()
        while remaining > 0:
            await asyncio.sleep(max(.1, min(5., remaining)))
            if clock_file is None:
                remaining = (await _simulator_clock(environment, "status"))["remaining_time_s"]
                continue
            try:
                remaining, last_update = read_status(clock_file, monotonic())
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if monotonic() - last_update >= MAX_STATUS_AGE_S:
                    raise AgentClockUnavailableError(
                        f"No fresh simulator clock status for {MAX_STATUS_AGE_S} seconds"
                    ) from exc
        raise AgentTimeoutError("Agent exhausted its wall time excluding simulator rendering")

    agent = asyncio.create_task(run(instruction, environment, context))
    watchdog = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait((agent, watchdog), return_when=asyncio.FIRST_COMPLETED)
        if watchdog in done:
            await watchdog
        await agent
    finally:
        for task in (agent, watchdog):
            if not task.done():
                task.cancel()
        failed = sys.exc_info()[0] is not None
        await asyncio.gather(agent, watchdog, return_exceptions=True)
        try:
            await _simulator_clock(environment, "finish")
        except AgentClockUnavailableError:
            if not failed:
                raise
            logging.getLogger(__name__).warning("Could not stop the simulator clock", exc_info=True)


class LabAtlasOracle(OracleAgent):
    """Use Harbor's Oracle runner on the same clock as model agents."""

    def __init__(self, *, logs_dir, task_dir, **kwargs):
        task_dir = Path(task_dir)
        super().__init__(logs_dir, task_dir, TrialPaths(logs_dir.parent), **kwargs)
        self._simulator_solution = (task_dir / "solution" / ORACLE_SIM_SOLVE).is_file()

    async def _run_in_sim(self, _instruction, environment, _context):
        result = await environment.service_exec(
            f"/bin/bash {ORACLE_SIM_DIR}/{ORACLE_SIM_SOLVE}", service="sim",
        )
        logs = self._trial_paths.agent_dir
        (logs / self._ORACLE_LOG_FILE).write_text(
            "\n".join(part for part in (result.stdout, result.stderr) if part),
            encoding="utf-8",
        )
        if result.return_code:
            (logs / "exit-code.txt").write_text(str(result.return_code), encoding="utf-8")

    async def run(self, instruction, environment, context):
        run = self._run_in_sim if self._simulator_solution else super().run
        await _run_with_clock(run, instruction, environment, context)


class LabAtlasCodex(Codex):
    """Keep Harbor's native runner and enforce LabAtlas's tool sandbox."""

    _REMOTE_CODEX_HOME = CODEX_HOME
    _REMOTE_CODEX_SECRETS_DIR = CODEX_SECRETS

    async def setup(self, environment):
        await super().setup(environment)
        await environment.upload_file(Path(__file__).with_name("model_clock_hook.py"), _REQUEST_HOOK)
        setup = "\n".join((
            "set -euC",
            f"install -d -m 0750 -o benchmark -g 1234 {INFERENCE_TIMING}/trace",
            f"mkfifo -m 0640 {_REQUEST_SIGNAL}",
            f"chown benchmark:1234 {_REQUEST_SIGNAL}",
            "install -d -m 0755 /etc/codex",
            f"printf %s {quote(_REQUEST_HOOK_CONFIG)} >/etc/codex/config.toml",
        ))
        result = await self.exec_as_root(environment, setup, timeout_sec=10)
        if result.return_code:
            raise RuntimeError("Could not install the trial's model request timing hooks.")
        # Classify a failed isolation check as setup failure before credentials are uploaded.
        await self.exec_as_agent(environment, "python3 -B -m simbench.harbor.container_agent --check",
                                 timeout_sec=35)

    async def run(self, instruction, environment, context):
        if self._resolve_auth_json_path() is None:
            raise ValueError("LabAtlas Codex requires a private trial credential file.")
        await _run_with_clock(super().run, instruction, environment, context)

    async def exec_as_agent(self, environment, command, env=None, cwd=None, timeout_sec=None):
        # The pinned Harbor runner hardcodes the bypass and pipes the runner output to tee.
        prefix = "if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; codex exec "
        if command.startswith(prefix):
            flags, _, prompt = command[len(prefix):].partition(" -- ")
            bypass = "--dangerously-bypass-approvals-and-sandbox "
            if not flags.startswith(bypass) or not prompt:
                raise RuntimeError("Unexpected Harbor Codex invocation.")
            sandbox = join([str(CODEX_BINARY), "-a", "never", "-C", str(WORKSPACE), *guard_flags()])
            env = {**(env or {}), "CODEX_ROLLOUT_TRACE_ROOT": str(INFERENCE_TIMING / "trace")}
            trace_flags = "-c rollout_trace.max_payload_bytes=32"
            ready = f"timeout 5 {_REQUEST_HOOK_COMMAND} --ready"
            command = f"set -o pipefail; {ready} && {sandbox} exec {trace_flags} {flags.removeprefix(bypass)} -- {prompt}"
        elif "--dangerously-bypass-approvals-and-sandbox" in command:
            raise RuntimeError("Unexpected Harbor Codex sandbox bypass.")
        result = await super().exec_as_agent(environment, command, env=env, cwd=cwd,
                                             timeout_sec=timeout_sec)
        if result.return_code != 0:
            raise NonZeroAgentExitCodeError(f"Harbor Codex command exited {result.return_code}.")
        return result
