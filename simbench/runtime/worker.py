"""Private per-episode process for Isaac singleton and bounded IPC."""
import argparse
import importlib.util
import json
import logging
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .cameras import CameraUnavailable, OrbitCamera
from .core import BackendError
from ..config.task_config import task_runtime_path
from .timing import render_reporter
from .trial_video import CLOSE_TIMEOUT


MAX_FRAME = 9_000_000


class ProcessSession:
    def __init__(self, task_dir, seed, startup_timeout=240, operation_timeout=90,
                 *, startup_cancelled=None, render_meter=None, episode_id=0):
        read_fd, write_fd = os.pipe()
        cancel_read = cancel_write = None
        self._resources = ExitStack()
        self.video = None
        try:
            cancel_read, cancel_write = os.pipe()
            os.set_blocking(cancel_read, False)
            environment = self._episode_environment()
            if export := os.environ.get("LABATLAS_TRIAL_ARTIFACT_DIR"):
                destination = Path(export) / f"episode-{episode_id}.mp4"
                # A replacement worker may record an initial frame before the reset commits.
                staging = Path(self._resources.enter_context(
                    tempfile.TemporaryDirectory(prefix=".video-", dir=destination.parent.parent)
                ))
                self.video = staging / destination.name, destination
                environment = {**(environment or os.environ), "LABATLAS_EPISODE_VIDEO": str(self.video[0])}
            if startup_cancelled is not None and startup_cancelled():
                raise ConnectionAbortedError("Simulator startup cancelled")
            self.process = subprocess.Popen([
                sys.executable, "-B", "-m", "simbench.runtime.worker",
                str(task_dir), str(seed), str(write_fd), str(cancel_read),
            ], stdin=subprocess.PIPE, pass_fds=(write_fd, cancel_read), env=environment)
        except BaseException:
            os.close(read_fd)
            if cancel_read is not None:
                os.close(cancel_read)
                os.close(cancel_write)
            self._resources.close()
            raise
        finally:
            os.close(write_fd)
        self.fd = read_fd
        self.cancel_read, self.cancel_write = cancel_read, cancel_write
        self.buffer = bytearray()
        self.timeout = operation_timeout
        self.render_meter = render_meter
        try:
            self.metadata = self._reply(startup_timeout, startup_cancelled=startup_cancelled,
                                        count_rendering=startup_cancelled is not None)
        except BaseException:
            self.abort()
            raise

    def _episode_environment(self):
        template = os.environ.get("LABATLAS_KIT_PORTABLE_TEMPLATE")
        if template is None:
            return None

        # A reset may warm a second Kit process while the current one is paused.
        root = Path(self._resources.enter_context(
            tempfile.TemporaryDirectory(prefix="episode-", dir=os.environ.get("TMPDIR"))
        ))
        paths = {
            "HOME": root / "home",
            "XDG_CACHE_HOME": root / "cache",
            "XDG_CONFIG_HOME": root / "config",
            "XDG_DATA_HOME": root / "data",
            "XDG_STATE_HOME": root / "state",
            "XDG_RUNTIME_DIR": root / "runtime",
            "TMPDIR": root / "tmp",
        }
        for directory in paths.values():
            directory.mkdir()
        portable = root / "kit-portable"
        shutil.copytree(template, portable)
        paths.update({
            "LABATLAS_KIT_PORTABLE_ROOT": portable,
            "CUDA_CACHE_PATH": paths["XDG_CACHE_HOME"] / "cuda",
            "__GL_SHADER_DISK_CACHE_PATH": portable / "cache/nv_shadercache",
        })
        return {**os.environ, **{key: str(path) for key, path in paths.items()}}

    def _reply(self, timeout, disconnected=None, *, startup_cancelled=None, count_rendering=False):
        meter = self.render_meter if count_rendering else None
        try:
            return self._read_reply(timeout, disconnected, startup_cancelled, meter)
        finally:
            if meter is not None:
                meter.end()

    def _read_reply(self, timeout, disconnected, startup_cancelled, meter):
        until = time.monotonic() + timeout
        while True:
            index = self.buffer.find(b"\n")
            if index >= 0:
                if index > MAX_FRAME:
                    raise BackendError("Worker response exceeds limit")
                line = self.buffer[:index]
                del self.buffer[:index+1]
                frame = json.loads(line)
                if isinstance(frame, dict) and frame.get("render") in ("start", "end"):
                    if meter is not None:
                        timestamp = frame["timestamp"]
                        if frame["render"] == "start":
                            meter.begin(timestamp)
                        else:
                            meter.end(timestamp)
                    continue
                if frame == {"ok": False, "value": "camera_unavailable"}:
                    raise CameraUnavailable("Simulator camera is temporarily unavailable")
                if not isinstance(frame, dict) or frame.get("ok") is not True:
                    raise BackendError("Worker operation failed")
                return frame["value"]
            if len(self.buffer) > MAX_FRAME:
                raise BackendError("Worker response exceeds limit")
            if startup_cancelled is not None and startup_cancelled():
                raise ConnectionAbortedError("Simulator startup cancelled")
            if disconnected is not None and disconnected():
                os.write(self.cancel_write, b"x")
                disconnected = None
            remaining = until - time.monotonic()
            if remaining <= 0:
                raise BackendError("Worker operation timed out")
            cancellable = disconnected is not None or startup_cancelled is not None
            poll = min(remaining, 0.02) if cancellable else remaining
            if not select.select([self.fd], [], [], poll)[0]:
                continue
            data = os.read(self.fd, 65_536)
            if not data:
                raise BackendError("Worker disconnected")
            self.buffer.extend(data)

    def _call(self, command, *args, disconnected=None):
        self.process.stdin.write(json.dumps([command, *args], allow_nan=False).encode() + b"\n")
        self.process.stdin.flush()
        return self._reply(self.timeout, disconnected,
                           count_rendering=command in {"observe", "camera_snapshot", "inspect_camera", "step", "step_until"})

    def spec(self):
        return self.metadata

    def observe(self, camera=None, *, depth=None):
        if depth is None:
            return self._call("observe", camera)
        return self._call("camera_snapshot", camera, depth)

    def inspect_camera(self, view):
        return self._call("inspect_camera", view)

    def step(self, action):
        return self._call("step", action)

    def step_until(self, action, seconds, disconnected):
        # A late disconnect from the previous request cannot cancel the next one.
        try:
            os.read(self.cancel_read, 1)
        except BlockingIOError:
            pass
        return self._call("step_until", action, time.monotonic() + seconds,
                          disconnected=disconnected)

    def kinematics(self, request):
        return self._call("kinematics", request)

    def evaluate(self):
        result = self._call("evaluate")
        self._publish_video()
        return result

    def _publish_video(self):
        if self.video is None:
            return
        staged, destination = self.video
        try:
            if staged.is_file():
                os.link(staged, destination)
                staged.unlink()
        except OSError:
            logging.getLogger(__name__).exception("Could not export episode video %s", destination.name)

    def abort(self):
        self.close(graceful=False)

    def close(self, graceful=True):
        if self.fd is None:
            return
        try:
            if graceful and self.process.poll() is None:
                try:
                    self.process.stdin.write(b'["close"]\n')
                    self.process.stdin.flush()
                    self._reply(min(self.timeout, CLOSE_TIMEOUT + 3))
                except Exception:
                    pass
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=3)
        finally:
            os.close(self.fd)
            os.close(self.cancel_read)
            os.close(self.cancel_write)
            self.fd = None
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            finally:
                if graceful:
                    self._publish_video()
                self._resources.close()


def worker(task_dir, seed, reply_fd, cancel_fd):
    def send(message):
        frame = json.dumps(message, allow_nan=False, separators=(",", ":"),
                           default=lambda value: value.item()).encode()  # NumPy scalars
        if len(frame) > MAX_FRAME:
            raise BackendError("Worker response exceeds limit")
        out.write(frame + b"\n")
        out.flush()

    def write(value, ok=True):
        send({"ok": ok, "value": value})

    rendered = 0.

    @contextmanager
    def report_render():
        nonlocal rendered
        started = time.monotonic()
        send({"render": "start", "timestamp": started})
        try:
            yield
        finally:
            ended = time.monotonic()
            rendered += ended - started
            send({"render": "end", "timestamp": ended})

    with os.fdopen(reply_fd, "wb") as out:
        render_reporter.set(report_render)
        session = orbit = None
        try:
            # The trusted launcher, not HTTP clients, selects the task directory.
            bridge = task_runtime_path(task_dir)
            spec = importlib.util.spec_from_file_location("labatlas_task_bridge", bridge)
            if spec is None or spec.loader is None:
                raise BackendError("Missing task bridge")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            sys.path.insert(0, str(bridge.parent))
            spec.loader.exec_module(module)
            session = module.create_session(seed)
            metadata = session.spec()
            calibration = metadata.get("camera_calibration", {})
            if "first_person" in calibration:
                orbit = OrbitCamera(session, calibration)
                metadata["free_camera"] = {"intrinsic_cv": orbit.intrinsics}
            write(metadata)
            for line in sys.stdin.buffer:
                command, *args = json.loads(line)
                if command == "close":
                    if orbit is not None:
                        orbit.close()
                    session.close()
                    session = None
                    write(None)
                    break
                if command in {"camera_snapshot", "inspect_camera"}:
                    try:
                        snapshot = (session.observe(args[0], depth=args[1]) if command == "camera_snapshot"
                                    else orbit.capture(args[0]))
                    except CameraUnavailable:
                        traceback.print_exc(file=sys.stderr)
                        write("camera_unavailable", ok=False)
                    else:
                        write(snapshot)
                    continue
                if command == "step_until":
                    action, deadline = args
                    previously_rendered = rendered

                    def stopped():
                        return (time.monotonic() - (rendered - previously_rendered) >= deadline
                                or bool(select.select([cancel_fd], [], [], 0)[0]))

                    step_until = getattr(session, "step_until", None)
                    if step_until is not None:
                        write(step_until(action, stopped))
                    else:
                        write(0 if stopped() else session.step(action))
                    continue
                if command not in {"observe", "step", "kinematics", "evaluate"}:
                    raise BackendError("Unknown private worker operation")
                write(getattr(session, command)(*args))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            try:
                write(None, ok=False)
            except OSError:
                pass
            return 1
        finally:
            if session is not None:
                try:
                    if orbit is not None:
                        orbit.close()
                finally:
                    session.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("fd", type=int)
    parser.add_argument("cancel_fd", type=int)
    args = parser.parse_args()
    raise SystemExit(worker(args.task_dir, args.seed, args.fd, args.cancel_fd))
