"""CPU-only P0 regression tests; does not boot Isaac or contact any provider."""
import base64
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import call, patch
from contextlib import closing
from pathlib import Path

from simbench.__main__ import reward
from simbench.client import RobotClient
from simbench.runtime.control import validated_action
from simbench.runtime.core import BackendError, Budget, RequestError, Trial, safe_spec
from simbench.runtime.server import RobotServer
from simbench.runtime.timing import InferenceSignals, InferenceTrace, RenderMeter
from simbench.runtime.trial_events import TrialEvents
from simbench.runtime.worker import ProcessSession


PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360606060000000050001a5f645400000000049454e44ae426082")
SPEC = dict(task_id="test_task", description="Fixed synthetic test",
            joint_limits_rad={"j0": [-1., 1.]}, instruments={"level_mm": "Calibrated level"},
            cameras=["main"], hidden_seed=12,
            robot={"tcp_frame": "flange", "tcp_reference_frame": "world"})


class FakeSession:
    def __init__(self, seed):
        self.seed = seed
        self.ticks = 0
        self.visited = False
        self.closed = False
        self.leak = False

    def spec(self):
        return SPEC

    def observe(self, camera=None):
        obs = {"proprio": {"joint_pos": {"j0": 0}}, "instrument": {"level_mm": 12.5}}
        if self.leak:
            obs["instrument"]["hidden_seed"] = self.seed
        if camera is not None:
            obs["camera"] = {camera: {"mime_type": "image/png", "data_b64": base64.b64encode(PNG).decode()}}
        return obs

    def step(self, action):
        self.ticks += action["steps"]
        self.visited |= action["type"] == "joint_position"
        return action["steps"]

    def evaluate(self):
        return {"success": self.visited, "private_check": 1}

    def close(self):
        self.closed = True


def wait(steps=1):
    return {"type": "wait", "steps": steps}


def move(position=0.5, steps=1):
    return {"type": "joint_position", "steps": steps, "positions_rad": {"j0": position}}


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.trial = Trial(FakeSession, 12, Budget(20, 4, 1, 1), lambda: self.now)
        self.addCleanup(self.trial.close)

    def test_observe_does_not_advance_and_image_budget_is_separate(self):
        trial = self.trial
        self.assertNotIn("hidden_seed", trial.spec)
        self.assertEqual(trial.spec["robot"]["tcp_frame"], "flange")
        self.assertIsNone(trial.observe({})[1])
        self.assertEqual(trial.observe({"camera": "main"})[1], PNG)
        with self.assertRaises(RequestError):
            trial.observe({"camera": "main"})
        self.assertEqual(trial.status()["executed_steps"], 0)
        self.assertEqual(trial.backend.ticks, 0)

    def test_metered_tool_request_is_applied_once_while_recording_each_tick(self):
        class MeteredSession(FakeSession):
            def __init__(self, seed):
                super().__init__(seed)
                self.doses = []

            def spec(self):
                return {**super().spec(), "physics_hz": 240,
                        "tool_controls": {"wash_beaker": [.001, 50]}}

            def step(self, action):
                if "tool_control" in action:
                    self.doses.append(action["tool_control"])
                return super().step(action)

        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            trial = Trial(MeteredSession, 12, Budget(20, 4, 1, 1), lambda: self.now,
                          trajectory_path=Path(tmp) / "trajectory.jsonl")
            try:
                dose = {"operation": "wash_beaker", "volume_ml": 4}
                row = {**move(steps=4), "tool_control": dose}
                self.assertEqual(trial.submit({"actions": [row]})["executed_steps"], 4)
                self.assertEqual(trial.backend.doses, [dose])
                self.assertEqual(trial.journal[0]["action"], row)
            finally:
                trial.close()

    def test_only_render_intervals_are_deducted_from_agent_wall_time(self):
        trial = self.trial
        self.now = 30
        trial.start_agent_clock()
        self.now = 34
        trial.render_meter.begin(self.now)
        self.now = 45
        self.assertEqual(trial.status_snapshot()["remaining_time_s"], 16)
        trial.render_meter.end(self.now)
        trial.reset({})
        self.now = 55
        trial.start_agent_clock()
        self.assertEqual(trial.status_snapshot()["remaining_time_s"], 6)
        self.now = 61
        trial.finish_agent_clock()
        self.now = 100
        verdict = trial.finalize()
        self.assertEqual(verdict["termination_reason"], "wall_clock")
        self.assertEqual(verdict["usage"]["elapsed_s"], 31)
        self.assertEqual(verdict["usage"]["render_seconds"], 11)
        self.assertEqual(verdict["usage"]["charged_wall_seconds"], 20)

    def test_model_and_render_overlap_is_charged_once(self):
        harbor = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=harbor, prefix=".inference-clock-") as tmp:
            root = Path(tmp)
            path = root / "trial" / "trace.jsonl"
            path.parent.mkdir()
            trace = InferenceTrace(root, offset=1000)
            self.addCleanup(trace.close)
            meter = RenderMeter(lambda: self.now, inference=trace)

            def event(kind, call, at):
                record = {"schema_version": 3, "wall_time_unix_ms": (1000 + at) * 1000,
                          "payload": {"type": kind, "inference_call_id": call}}
                with path.open("a") as output:
                    output.write(json.dumps(record) + "\n")

            meter.begin(2)
            self.now = 3
            self.assertEqual(meter.snapshot(), (3, 0, 1))
            event("inference_started", "a", 3)
            event("inference_started", "b", 4)
            event("inference_completed", "a", 5)
            self.now = 6
            self.assertEqual(meter.snapshot(), (6, 1, 4))
            event("inference_completed", "b", 7)
            meter.end(9)
            self.now = 10
            self.assertEqual(meter.snapshot(), (10, 3, 7))
            self.assertEqual(meter.charged_now(), 7)
            self.assertEqual(meter.snapshot(6), (6, 1, 4))

    def test_request_signals_deduct_idle_rendering_with_an_unavailable_trace(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        for fault in ("missing", "unreadable", "corrupt"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory(dir=scratch) as tmp:
                root = Path(tmp)
                trace_path = root / "session" / "trace.jsonl"
                if fault != "missing":
                    trace_path.parent.mkdir()
                    trace_path.write_text("{invalid}\n")
                    if fault == "unreadable":
                        trace_path.chmod(0)
                fifo = root / "requests.fifo"
                os.mkfifo(fifo)
                self.now = 0
                with closing(InferenceTrace(root, offset=1000)) as trace, closing(InferenceSignals(fifo)) as signals:
                    meter = RenderMeter(lambda: self.now, inference=trace, signals=signals)
                    if fault == "unreadable":
                        with patch.object(Path, "open", side_effect=PermissionError):
                            meter.snapshot()
                        self.assertTrue(trace.failed)
                    else:
                        meter.snapshot()
                    fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                    with os.fdopen(fd, "wb", buffering=0) as writer:
                        def send(*event):
                            writer.write((json.dumps(event) + "\n").encode())

                        send(0, "ready")
                        meter.begin(1)
                        self.now = 3
                        self.assertEqual(meter.snapshot(), (3, 2, 2))
                        self.assertEqual(meter.inference_state(), "request_signals")
                        send(3, "start", "first", 1)
                        send(4, "start", "second", 1)
                        send(5, "end", "first", 1)
                        self.now = 6
                        self.assertEqual(meter.snapshot(), (6, 2, 5))
                        send(7, "end", "second", 1)
                        meter.end(9)
                        self.now = 10
                        self.assertEqual(meter.snapshot(), (10, 4, 8))
                        self.assertEqual(meter.charged_now(), 6)
                        self.assertEqual(meter.snapshot(6), (6, 2, 5))

    def test_evaluation_events_are_available_before_finalization(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            fifo = root / "requests.fifo"
            os.mkfifo(fifo)
            request_id = "f1af4505-46d7-4c26-889f-948944932103"
            path = root / "evaluation_events.jsonl"
            with (closing(TrialEvents(path)) as events,
                  closing(InferenceTrace(root)) as trace,
                  closing(InferenceSignals(fifo, emit=events.record)) as signals):
                meter = RenderMeter(inference=trace, signals=signals, emit=events.record)
                with closing(Trial(FakeSession, 12, Budget(20, 4, 1, 1),
                                   render_meter=meter, emit=events.record)) as trial:
                    trial.start_agent_clock()
                    signals.refresh()
                    hook = [sys.executable, "-B", str(Path(__file__).resolve().parents[1] / "simbench" / "harbor" / "model_clock_hook.py"), str(fifo)]
                    for phase in ("PreModelRequest", "PostModelRequest"):
                        payload = {
                            "hook_event_name": phase, "kind": "sampling", "request_id": request_id,
                            "attempt_number": 1, "status": "completed", "cwd": "/private",
                            "token_usage": {"input_tokens": 9, "cached_input_tokens": 5, "output_tokens": 2,
                                            "unrelated": "ignore"},
                        }
                        subprocess.run(hook, input=json.dumps(payload), text=True, check=True, timeout=5)
                    meter.begin(time.monotonic())
                    meter.end()
                    trial.submit({"actions": [move(steps=2)]})
                    trial.observe({"camera": "main"})
                    trial.reset({})
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    by_event = {row["event"]: row for row in rows}
                    self.assertEqual(set(by_event), {
                        "trial_started", "model_request_start", "model_request_end", "render",
                        "robot_action", "camera_capture", "reset",
                    })
                    self.assertEqual(by_event["model_request_start"]["request_id"], request_id)
                    self.assertEqual(by_event["model_request_end"]["details"], {
                        "kind": "sampling", "status": "completed",
                        "token_usage": {"input_tokens": 9, "cached_input_tokens": 5, "output_tokens": 2},
                    })
                    robot, camera, reset = (by_event[kind] for kind in ("robot_action", "camera_capture", "reset"))
                    self.assertEqual((robot["control_row"], robot["physics_step"], robot["episode"]), (1, 2, 0))
                    self.assertEqual((camera["cameras"], camera["physics_step"]), (["main"], 2))
                    self.assertGreaterEqual(camera["wall_time_unix_s"], robot["wall_time_unix_s"])
                    self.assertEqual((reset["control_row"], reset["episode_step"], reset["episode"]), (2, 0, 1))
                    verdict = trial.finalize()
                    self.assertEqual(verdict["usage"]["action_rows"], 1)
                    self.assertEqual(verdict["usage"]["inference_timing"], "request_signals")
                    self.assertEqual(json.loads(path.read_text().splitlines()[-1])["event"], "trial_ended")

    def test_request_signals_replace_a_stale_but_readable_trace(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            path = root / "session" / "trace.jsonl"
            path.parent.mkdir()
            path.write_text(json.dumps({
                "schema_version": 3, "wall_time_unix_ms": 1001000,
                "payload": {"type": "inference_started", "inference_call_id": "trace-request"},
            }) + "\n")
            fifo = root / "requests.fifo"
            os.mkfifo(fifo)
            with closing(InferenceTrace(root, offset=1000)) as trace, closing(InferenceSignals(fifo)) as signals:
                meter = RenderMeter(lambda: self.now, inference=trace, signals=signals)
                meter.snapshot()
                with os.fdopen(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0) as writer:
                    writer.write(b'[0,"ready"]\n[1,"start","first",1]\n[2,"end","first",1]\n'
                                 b'[5,"start","second",1]\n[6,"end","second",1]\n')
                meter.begin(1)
                meter.end(8)
                self.now = 9
                self.assertEqual(meter.snapshot(), (9, 5, 7))
                self.assertEqual(meter.snapshot(6), (6, 3, 5))
                self.assertEqual(meter.inference_state(), "request_signals")
                self.assertFalse(trace.failed)

    def test_missing_request_end_does_not_override_rollout_idle_boundary(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            path = root / "session" / "trace.jsonl"
            path.parent.mkdir()
            rollout = [
                (1, "inference_started", "rollout-first"),
                (2, "inference_completed", "rollout-first"),
                (5, "inference_started", "rollout-second"),
                (6, "inference_completed", "rollout-second"),
            ]
            path.write_text("".join(json.dumps({
                "schema_version": 3, "wall_time_unix_ms": (1000 + stamp) * 1000,
                "payload": {"type": kind, "inference_call_id": call},
            }) + "\n" for stamp, kind, call in rollout))
            fifo = root / "requests.fifo"
            os.mkfifo(fifo)
            self.now = 0
            with closing(InferenceTrace(root, offset=1000)) as trace, closing(InferenceSignals(fifo)) as signals:
                meter = RenderMeter(lambda: self.now, inference=trace, signals=signals)
                meter.snapshot()
                with os.fdopen(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0) as writer:
                    writer.write(b'[1,"start","unclosed",1]\n[5,"start","second",1]\n'
                                 b'[6,"end","second",1]\n[8,"start","third",1]\n')
                meter.begin(1)
                meter.end(8)
                self.now = 9
                self.assertEqual(meter.snapshot(), (9, 5, 7))
                self.assertEqual(meter.inference_state(), "live")

    def test_request_signals_preserve_overlap_after_a_trace_breaks(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            trace_path = root / "session" / "trace.jsonl"
            trace_path.parent.mkdir()
            trace_path.write_text(json.dumps({
                "schema_version": 3, "wall_time_unix_ms": 1002000,
                "payload": {"type": "inference_started", "inference_call_id": "log-request"},
            }) + "\n")
            fifo = root / "requests.fifo"
            os.mkfifo(fifo)
            self.now = 3
            with closing(InferenceTrace(root, offset=1000)) as trace, closing(InferenceSignals(fifo)) as signals:
                meter = RenderMeter(lambda: self.now, inference=trace, signals=signals)
                meter.begin(1)
                self.assertEqual(meter.snapshot(), (3, 1, 2))
                with os.fdopen(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0) as writer:
                    writer.write(b'[0,"ready"]\n[2,"start","hook-request",1]\n[4,"end","hook-request",1]\n')
                trace_path.unlink()
                meter.end(6)
                self.now = 7
                self.assertEqual(meter.snapshot(), (7, 3, 5))
                self.assertEqual(meter.inference_state(), "request_signals")

    def test_request_signals_do_not_credit_rendering_before_the_agent_clock(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            fifo = root / "requests.fifo"
            os.mkfifo(fifo)
            self.now = 10
            with closing(InferenceTrace(root, offset=1000)) as trace, closing(InferenceSignals(fifo)) as signals:
                meter = RenderMeter(lambda: self.now, inference=trace, signals=signals)
                meter.begin(1)
                meter.end(9)
                with closing(Trial(FakeSession, 12, Budget(20), render_meter=meter)) as trial:
                    meter.begin(11)
                    meter.end(13)
                    self.now = 14
                    trial.start_agent_clock()
                    self.assertEqual(trial.status_snapshot()["remaining_time_s"], 20)
                    with os.fdopen(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0) as writer:
                        writer.write(b'[14,"ready"]\n[14,"start","request",1]\n')
                    self.now = 17
                    self.assertEqual(trial.status_snapshot()["remaining_time_s"], 17)
                    self.assertEqual(trial.clock(), 17)
                    self.assertEqual(trial.finalize()["usage"]["render_seconds"], 0)

    def test_invalid_action_and_overbudget_batch_are_atomic(self):
        for actions in ([move(), move(2)], [wait(True)], [wait(1), wait(4)], [move(float("nan"))],
                        [move(True)], [dict(wait(), success=True)], [wait(0)]):
            with self.subTest(actions=actions):
                with self.assertRaises(RequestError):
                    self.trial.submit({"actions": actions})
        self.assertEqual(self.trial.backend.ticks, 0)
        self.assertFalse(self.trial.finalize()["evaluation"]["success"])

    def test_seconds_resolve_to_task_ticks_and_batch_errors_are_atomic(self):
        for hz in (240, 480):
            class TimedSession(FakeSession):
                def spec(self):
                    return {**super().spec(), "physics_hz": hz}

            trial = Trial(TimedSession, 12)
            self.addCleanup(trial.close)
            timed = {"type": "wait", "seconds": 0.1}
            for invalid in (dict(timed, steps=1), dict(timed, seconds=0.003), dict(timed, seconds=True)):
                with self.subTest(hz=hz, action=invalid), self.assertRaises(RequestError):
                    trial.submit({"actions": [timed, invalid]})
            self.assertEqual(trial.backend.ticks, 0)
            result = trial.submit({"actions": [timed, wait(1)]})
            self.assertEqual(result["executed_steps"], hz // 10 + 1)

    def test_trajectory_records_measured_ticks_and_reset_boundaries(self):
        class MeasuredSession(FakeSession):
            def spec(self):
                return {**super().spec(), "physics_hz": 240}

            def observe(self, camera=None):
                return {
                    "proprio": {"joint_pos": {"j0": self.ticks / 100},
                                "joint_vel": {"j0": .05}, "gripper_opening": .03},
                    "tcp_pose": {"position_m": [self.ticks / 1000, 0, 0],
                                 "quaternion_wxyz": [1, 0, 0, 0]},
                }

        harbor = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=harbor, prefix=".trajectory-test-") as directory:
            path = Path(directory) / "trajectory.jsonl"
            with closing(Trial(MeasuredSession, 12, Budget(20, 30, 0, 1),
                               trajectory_path=path)) as trial:
                trial.submit({"actions": [move(steps=7)]})
                trial.reset({})
                trial.submit({"actions": [wait(steps=5)]})
                result = trial.finalize()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(result["trajectory"], {
                "artifact": "trajectory.npz", "raw_artifact": path.name, "status": "saved",
                "physics_hz": 240, "sample_hz": 240, "samples": 14,
            })
            import numpy as np
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
                self.assertEqual(archive["joint_names"].tolist(), ["j0"])
                self.assertEqual(archive["arm_names"].tolist(), ["tool"])
                self.assertEqual(archive["gripper_names"].tolist(), ["tool"])
                self.assertEqual(archive["episode"].tolist(), [r["episode"] for r in rows])
                self.assertEqual(archive["physics_steps"].tolist(), [r["physics_steps"] for r in rows])
                self.assertEqual(archive["sim_time_s"].tolist(), [r["sim_time_s"] for r in rows])
                self.assertEqual(archive["joint_positions_rad"][:, 0].tolist(),
                                 [r["joint_positions_rad"]["j0"] for r in rows])
                self.assertEqual(archive["joint_velocities_rad_s"][:, 0].tolist(), [.05] * len(rows))
                self.assertEqual(archive["tcp_position_m"][:, 0].tolist(),
                                 [r["tcp_poses"]["tool"]["position_m"] for r in rows])
                self.assertEqual(archive["tcp_quaternion_wxyz"][:, 0].tolist(), [[1, 0, 0, 0]] * len(rows))
                self.assertEqual(archive["gripper_openings_m"][:, 0].tolist(), [.03] * len(rows))
            self.assertEqual([(row["episode"], row["physics_steps"], row["episode_steps"])
                              for row in rows],
                             [(0, tick, tick) for tick in range(8)]
                             + [(1, tick + 7, tick) for tick in range(6)])
            self.assertEqual(rows[7]["joint_positions_rad"], {"j0": .07})
            self.assertEqual(rows[7]["joint_velocities_rad_s"], {"j0": .05})
            self.assertEqual(rows[7]["tcp_poses"]["tool"]["position_m"], [.007, 0, 0])
            self.assertEqual(rows[7]["gripper_openings_m"], {"tool": .03})
            self.assertEqual(rows[8]["sim_time_s"], 0)
            self.assertEqual(rows[-1]["trial_sim_time_s"], 12/240)
            self.assertEqual(result["usage"]["images"], 0)
            self.assertEqual([row.get("physics_ticks") for row in result["journal"]], [7, None, 5])

    def test_reset_restarts_backend_but_does_not_restore_quotas(self):
        trial = self.trial
        first = trial.backend
        self.assertEqual(trial.submit({"actions": [move(steps=2)]})["executed_rows"], 1)
        trial.observe({"camera": "main"})
        with self.assertRaises(RequestError):
            trial.reset({"seed": 999})
        trial.reset({})
        self.assertEqual(trial.backend.seed, 12)
        self.assertTrue(first.closed)
        self.assertEqual(trial.backend.ticks, 0)
        self.assertEqual(trial.status()["remaining_steps"], 2)
        self.assertEqual(trial.status()["remaining_images"], 0)
        with self.assertRaises(RequestError):
            trial.reset({})
        self.assertFalse(trial.finalize()["evaluation"]["success"])

    def test_background_reset_pauses_actions_until_one_commit(self):
        prepared = threading.Event()
        ready = threading.Event()
        replacement = FakeSession(12)

        def start_replacement(_seed, cancelled, *, episode_id):
            self.assertEqual(episode_id, 1)
            prepared.set()
            ready.wait(3)
            self.assertFalse(cancelled())
            return replacement

        trial = Trial(FakeSession, 12, Budget(20, 4, 1, 2), lambda: self.now,
                      reset_factory=start_replacement)
        self.addCleanup(trial.close)
        original = trial.backend
        trial.submit({"actions": [move(steps=2)]})
        with RobotServer(("127.0.0.1", 0), trial) as server:
            serve = threading.Thread(target=server.serve_forever)
            serve.start()
            client = RobotClient(f"http://127.0.0.1:{server.server_port}", timeout=1, use_proxy=False)
            try:
                accepted = client.reset(wait=False)
                self.assertTrue(accepted["reset_in_progress"])
                self.assertTrue(prepared.wait(1))
                self.assertTrue(client.status()["reset_in_progress"])
                self.assertIs(trial.backend, original)
                with self.assertRaisesRegex(RuntimeError, "reset is in progress"):
                    client.submit([move(steps=1)])
                with self.assertRaisesRegex(RuntimeError, "reset is in progress"):
                    client.reset(wait=False)
                ready.set()
                self.assertTrue(trial.reset_complete.wait(2))
                state = client.status()
                self.assertFalse(state["reset_in_progress"])
                self.assertEqual(state["remaining_resets"], 1)
                self.assertEqual(state["executed_steps"], 2)
                self.assertEqual(replacement.ticks, 0)
                self.assertTrue(original.closed)
            finally:
                ready.set()
                server.shutdown()
                serve.join(2)

    def test_episode_video_names_follow_committed_resets(self):
        scratch = Path(__file__).resolve().parents[1] / ".runtime" / "harbor"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            work = Path(directory)
            export = work / "export"
            export.mkdir()
            (work / "harbor_bridge.py").write_text(
                "import os\nfrom pathlib import Path\n"
                "from tests.test_runtime import FakeSession\n"
                "class Recording(FakeSession):\n"
                "    def __init__(self, seed):\n"
                "        super().__init__(seed)\n"
                "        self.video = Path(os.environ['LABATLAS_EPISODE_VIDEO'])\n"
                "        self.video.write_bytes(b'fixture')\n"
                "    def evaluate(self):\n"
                "        return {'success': False, 'video': {'status': 'saved', 'artifact': self.video.name}}\n"
                "def create_session(seed): return Recording(seed)\n"
            )
            disconnected = False
            attempted = []

            def factory(seed):
                return ProcessSession(work, seed, 5, 4)

            def replacement(seed, cancelled, *, episode_id):
                nonlocal disconnected
                session = ProcessSession(work, seed, 5, 4, startup_cancelled=cancelled, episode_id=episode_id)
                attempted.append(episode_id)
                disconnected = len(attempted) == 1
                return session

            with patch.dict(os.environ, {"LABATLAS_TRIAL_ARTIFACT_DIR": str(export)}):
                with closing(Trial(factory, 12, Budget(30, 4, 1, 2), reset_factory=replacement)) as trial:
                    self.assertEqual(list(export.iterdir()), [])
                    with self.assertRaises(ConnectionAbortedError):
                        trial.reset({}, disconnected=lambda: disconnected)
                    self.assertEqual(list(export.iterdir()), [])
                    trial.reset({})
                    self.assertEqual([p.name for p in export.iterdir()], ["episode-0.mp4"])
                    trial.reset({})
                    self.assertEqual({p.name for p in export.iterdir()}, {"episode-0.mp4", "episode-1.mp4"})
                    verdict = trial.finalize()
                    self.assertEqual(verdict["evaluation"]["video"]["artifact"], "episode-2.mp4")
                    self.assertEqual((export / "episode-2.mp4").read_bytes(), b"fixture")
            self.assertEqual(attempted, [1, 1, 2])
            self.assertEqual(list(work.glob(".video-*")), [])

    def test_numpy_values_in_the_evaluation_reach_the_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "harbor_bridge.py").write_text(
                "import numpy as np\n"
                "from tests.test_runtime import FakeSession\n"
                "class NumpyVerdict(FakeSession):\n"
                "    def evaluate(self):\n"
                "        return {'success': np.bool_(False), 'count': np.int64(3)}\n"
                "def create_session(seed): return NumpyVerdict(seed)\n"
            )
            with closing(Trial(lambda seed: ProcessSession(work, seed, 5, 4), 12, Budget(30))) as trial:
                verdict = trial.finalize()
            self.assertEqual(verdict["evaluation"], {"success": False, "count": 3})
            self.assertIs(verdict["evaluation"]["success"], False)

    def test_scoring_does_not_wait_for_a_reset_at_deadline(self):
        started, release, scored = threading.Event(), threading.Event(), threading.Event()
        reset_errors, verdicts = [], []
        candidate = FakeSession(12)

        def start_replacement(_seed, _cancelled, *, episode_id):
            self.assertEqual(episode_id, 1)
            started.set()
            release.wait(3)
            return candidate

        trial = Trial(FakeSession, 12, Budget(20, 4, 1, 1), lambda: self.now,
                      reset_factory=start_replacement)
        self.addCleanup(trial.close)
        original = trial.backend
        trial.submit({"actions": [move(steps=2)]})

        def reset():
            try:
                trial.reset({})
            except RequestError as exc:
                reset_errors.append(exc.status)

        def finalize():
            verdicts.append(trial.finalize())
            scored.set()

        reset_thread = threading.Thread(target=reset)
        score_thread = threading.Thread(target=finalize)
        reset_thread.start()
        try:
            self.assertTrue(started.wait(1))
            self.now = 21
            score_thread.start()
            self.assertTrue(scored.wait(1), "Grading waited for a warming replacement")
        finally:
            release.set()
            reset_thread.join(4)
            if score_thread.ident is not None:
                score_thread.join(4)
        self.assertEqual(reset_errors, [409])
        self.assertTrue(candidate.closed)
        self.assertIs(trial.backend, original)
        self.assertEqual(verdicts[0]["termination_reason"], "wall_clock")
        self.assertTrue(verdicts[0]["evaluation"]["success"])
        self.assertEqual(verdicts[0]["usage"]["resets"], 0)

    def test_velocity_requires_finite_declared_caps_and_matching_positions(self):
        class BoundedSession(FakeSession):
            def spec(self):
                return {**super().spec(), "joint_velocity_limits_rad_s": {"j0": 0.5}}
        bounded = Trial(BoundedSession, 7)
        self.addCleanup(bounded.close)
        self.assertEqual(bounded.spec["joint_velocity_limits_rad_s"], {"j0": 0.5})
        for velocity in ({"j0": True}, {"j0": 0.501}, {"no_joint": 0}, {}, {"j0": float("inf")}):
            with self.subTest(velocity=velocity), self.assertRaises(RequestError):
                bounded.submit({"actions": [dict(move(), velocity_rad_s=velocity)]})
        self.assertEqual(bounded.status()["executed_steps"], 0)
        with self.assertRaises(RequestError):
            self.trial.submit({"actions": [dict(move(), velocity_rad_s={"j0": 0})]})
        self.assertEqual(bounded.submit({"actions": [dict(move(), velocity_rad_s={"j0": -0.5})]})["executed_rows"], 1)

    def test_gripper_limit_spec_is_opt_in_and_validated(self):
        self.assertNotIn("gripper_limits_m", self.trial.spec)
        self.assertNotIn("grippers_m", self.trial.spec["actions"]["joint_position"])
        for limits in (None, [], {"middle": [0, .04]}, {"left": [1, 0]},
                       {"left": [True, .04]}, {"right": [0, float("inf")]}):
            with self.subTest(limits=limits), self.assertRaises(BackendError):
                safe_spec({**SPEC, "gripper_limits_m": limits})

    def test_gripper_effort_is_opt_in_and_bounded(self):
        class EffortSession(FakeSession):
            def spec(self):
                return {**super().spec(), "gripper_limits_m": {"left": [0., .04]},
                        "gripper_effort_limits_n": {"left": [-30., 30.]}}

        trial = Trial(EffortSession, 7)
        self.addCleanup(trial.close)
        commands = trial.spec["actions"]["joint_position"]
        self.assertEqual(commands["gripper_effort_n"], {"left": [-30., 30.]})
        for effort in ({"left": -30.001}, {"right": 1.}, {"left": True}, {"left": float("inf")}):
            with self.subTest(effort=effort), self.assertRaises(RequestError):
                trial.submit({"actions": [dict(move(), gripper_effort_n=effort)]})
        with self.assertRaises(RequestError):
            self.trial.submit({"actions": [dict(move(), gripper_effort_n={"left": -10.})]})
        self.assertEqual(trial.status()["executed_steps"], 0)
        accepted = trial.submit({"actions": [dict(move(), gripper_effort_n={"left": -10.})]})
        self.assertEqual(accepted["executed_rows"], 1)

    def test_gripper_only_and_joint_with_gripper(self):
        class GripperSession(FakeSession):
            def spec(self):
                return {**super().spec(), "gripper_limits_m": {"left": [0, .04], "right": [0, .03]},
                        "joint_velocity_limits_rad_s": {"j0": 0.5}}

        trial = Trial(GripperSession, 7)
        self.addCleanup(trial.close)
        self.assertEqual(trial.spec["gripper_limits_m"], {"left": [0, .04], "right": [0, .03]})
        self.assertIn("grippers_m", trial.spec["actions"]["joint_position"])
        grip = {"type": "joint_position", "steps": 1, "grippers_m": {"left": .04}}
        rows = [grip, dict(grip, positions_rad={}),
                dict(move(), grippers_m={"left": 0, "right": .03}, velocity_rad_s={"j0": 0.5})]
        self.assertEqual(trial.submit({"actions": rows})["executed_rows"], 3)
        self.assertEqual([row["action"] for row in trial.journal], rows)
        with self.assertRaises(RequestError):
            self.trial.submit({"actions": [dict(move(), grippers_m={"left": 0})]})

    def test_invalid_grippers_cannot_partially_execute_a_batch(self):
        class GripperSession(FakeSession):
            def spec(self):
                return {**super().spec(), "gripper_limits_m": {"left": [0, .04]},
                        "joint_velocity_limits_rad_s": {"j0": 0.5}}

        trial = Trial(GripperSession, 7)
        self.addCleanup(trial.close)
        grip = {"type": "joint_position", "steps": 1, "grippers_m": {"left": .02}}
        for bad_grippers in (None, [], {}, {"left": False}, {"left": float("nan")},
                             {"left": float("inf")}, {"left": -.0001}, {"left": .0401},
                             {"right": .01}, {"middle": .01}):
            with self.subTest(bad_grippers=bad_grippers), self.assertRaises(RequestError):
                trial.submit({"actions": [move(), dict(grip, grippers_m=bad_grippers)]})
        for invalid in (dict(grip, positions_rad=None), dict(grip, velocity_rad_s={"j0": .1}),
                        dict(wait(), grippers_m={"left": .01}),
                        {"type": "joint_position", "steps": 1, "positions_rad": {}}):
            with self.subTest(invalid=invalid), self.assertRaises(RequestError):
                trial.submit({"actions": [move(), invalid]})
        self.assertEqual(trial.status()["executed_steps"], 0)
        self.assertEqual(trial.backend.ticks, 0)

    def test_individual_finger_commands_require_declared_limits(self):
        class FingerSession(FakeSession):
            def spec(self):
                return {**super().spec(), "gripper_limits_m": {"left": [0, .04]},
                        "gripper_velocity_limits_m_s": {"left": .05}}

        trial = Trial(FingerSession, 7)
        self.addCleanup(trial.close)
        row = {"type": "joint_position", "steps": 1, "grippers_m": {"left": [.01, .02]},
               "gripper_velocity_m_s": {"left": [-.03, .04]}}
        for targets, velocity in (
            ({"left": [.01]}, row["gripper_velocity_m_s"]),
            (row["grippers_m"], {"right": [0, 0]}),
            (row["grippers_m"], {"left": [0, .051]}),
        ):
            with self.subTest(targets=targets, velocity=velocity), self.assertRaises(RequestError):
                trial.submit({"actions": [move(), dict(row, grippers_m=targets, gripper_velocity_m_s=velocity)]})
        self.assertEqual(trial.status()["executed_steps"], 0)
        self.assertEqual(trial.submit({"actions": [row]})["executed_steps"], 1)
        self.assertEqual(trial.journal[-1]["action"], row)

    def test_backend_uses_declared_finger_velocity_limits(self):
        row = {"type": "joint_position", "steps": 1, "grippers_m": {"left": [.01, .02]},
               "gripper_velocity_m_s": {"left": [-.08, .08]}}
        positions = {"left": [0, .04]}
        with self.assertRaisesRegex(ValueError, "gripper feed-forward"):
            validated_action(row, {}, {}, positions)
        self.assertEqual(validated_action(
            row, {}, {}, positions, gripper_velocities={"left": .1})[0], 1)
        with self.assertRaisesRegex(ValueError, "gripper feed-forward"):
            validated_action(row, {}, {}, positions, gripper_velocities={"left": .07})

    def test_trusted_positive_and_timeout(self):
        trial = self.trial
        trial.submit({"actions": [move(), wait()]})
        self.now = 21
        self.assertEqual(trial.status()["termination_reason"], "wall_clock")
        with self.assertRaises(RequestError):
            trial.submit({"actions": [wait()]})
        result = trial.finalize()
        self.assertTrue(result["evaluation"]["success"])
        self.assertEqual(result["seed"], 12)
        self.assertEqual(result["usage"]["physics_steps"], 2)
        self.assertIs(trial.finalize(), result)

    def test_leaking_observation_is_refused(self):
        self.trial.backend.leak = True
        with self.assertRaisesRegex(RequestError, "Simulator operation failed"):
            self.trial.observe({})
        final = self.trial.finalize()
        self.assertEqual(final["termination_reason"], "backend_error")
        self.assertIsNone(final["evaluation"])


    def test_worker_failure_at_deadline_is_not_a_fabricated_score(self):
        trial = self.trial

        def interrupted(_action):
            self.now = 20
            raise TimeoutError

        trial.backend.step = interrupted
        with self.assertRaises(RequestError):
            trial.submit({"actions": [wait()]})
        result = trial.finalize()
        self.assertEqual(result["termination_reason"], "backend_error")
        self.assertEqual(result["usage"]["physics_steps"], 0)
        self.assertIsNone(result["evaluation"])


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.trial = Trial(FakeSession, 12)
        self.server = RobotServer(("127.0.0.1", 0), self.trial)
        self.addCleanup(self.trial.close)
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.client = RobotClient(f"http://127.0.0.1:{self.server.server_port}")

    def test_client_and_binary_response(self):
        self.assertEqual(self.client.spec()["task_id"], "test_task")
        self.assertNotIn("seed", self.client.status())
        self.assertEqual(self.client.observe(camera="main")["camera"]["main"]["data"], PNG)
        self.assertEqual(self.client.submit([wait(4)])["executed_steps"], 4)
        self.assertNotIn("private_check", self.client.status())
        for route in ("/state", "/success", "/evaluate"):
            with self.subTest(route=route), self.assertRaisesRegex(RuntimeError, "404"):
                self.client._request(route)

    def test_status_is_available_during_a_trusted_operation(self):
        polling = RobotClient(self.client.base_url, timeout=2)
        with self.trial.lock:
            status = polling.status()
        self.assertEqual(status["executed_steps"], 0)
        self.assertFalse(status["done"])

    def test_json_duplicates_nonfinite_bad_schema_and_size(self):
        for raw, code in ((b'{"actions":[],"actions":[]}', 400),
                          (b'{"actions":[{"type":"wait","steps":NaN}]}', 400),
                          (b'{"actions":[{"type":"wait","steps":true}]}', 400),
                          (b"x" * 65537, 413)):
            with self.subTest(code=code):
                conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
                try:
                    conn.request("POST", "/submit", body=raw, headers={"Content-Type": "application/json"})
                    result = conn.getresponse()
                    self.assertEqual(result.status, code)
                    result.read()
                finally:
                    conn.close()
        self.assertEqual(self.client.status()["executed_steps"], 0)


class LauncherTest(unittest.TestCase):
    def test_default_reset_uses_raw_request_timeout_when_available(self):
        robot = RobotClient()
        with patch.object(robot, "_request", side_effect=[{"reset_request_timeout_s": 2480}, {}]) as request:
            robot.reset()
        self.assertEqual(request.call_args_list, [call("/spec"), call("/reset", {}, timeout=2480)])
        with patch.object(robot, "_request", side_effect=[{}, {"remaining_time_s": 890}, {}]) as request:
            robot.reset()
        self.assertEqual(request.call_args_list, [call("/spec"), call("/status"), call("/reset", {}, timeout=895)])
        with patch.object(robot, "_request") as request:
            robot.reset(timeout=.25)
        request.assert_called_once_with("/reset", {}, timeout=.25)

    def test_default_reset_waits_for_accepted_background_reset(self):
        robot = RobotClient()
        replies = [
            {"reset_request_timeout_s": 20, "background_reset": True},
            {"reset_in_progress": True, "remaining_resets": 2},
            {"reset_in_progress": False, "remaining_resets": 1},
        ]
        with (patch.object(robot, "_request", side_effect=replies) as request,
              patch("simbench.client.sleep")):
            self.assertEqual(robot.reset(), replies[-1])
        self.assertEqual(request.call_args_list, [
            call("/spec"), call("/reset", {"wait": False}, timeout=None), call("/status"),
        ])

    def test_worker_cli_and_trusted_signal(self):
        harbor = Path(__file__).resolve().parents[1]
        # Explicit dir: no temporary test files outside the user's harbor scope.
        with tempfile.TemporaryDirectory(dir=harbor, prefix=".labatlas-api-test-") as tmp:
            work = Path(tmp)
            (work / "harbor_bridge.py").write_text(
                'from tests.test_runtime import FakeSession\n'
                'def create_session(seed):\n    print("init info, not an IPC frame", flush=True)\n'
                '    return FakeSession(seed)\n',
                encoding="utf-8",
            )
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            out, pidfile = work/"private", work/"server.pid"
            process = subprocess.Popen([sys.executable, "-B", "-m", "simbench", "serve",
                                         "--task-dir", str(work), "--results-dir", str(out),
                                         "--pid-file", str(pidfile), "--port", str(port),
                                         "--seed", "887", "--startup-timeout", "10"], cwd=harbor)
            try:
                self._wait_for(pidfile, process)
                self.assertEqual(int(pidfile.read_text()), process.pid)
                client = RobotClient(f"http://127.0.0.1:{port}", timeout=5)
                self.assertEqual(client.status()["executed_steps"], 0)
                client.submit([move()])
                os.kill(process.pid, signal.SIGUSR1)
                result_path = out/"result.json"
                self._wait_for(result_path, process)
                self.assertEqual(reward(result_path), "1\n")
                self.assertEqual(json.loads(result_path.read_text())["seed"], 887)
                self.assertTrue(client.status()["done"])
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    def test_worker_commits_only_completed_steps_on_disconnect_and_deadline(self):
        harbor = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=harbor, prefix=".labatlas-api-test-") as tmp:
            work = Path(tmp)
            stepped = work / "stepped"
            (work / "harbor_bridge.py").write_text(
                "import time\n"
                "from pathlib import Path\n"
                "from tests.test_runtime import FakeSession\n"
                "class SlowSession(FakeSession):\n"
                "    def step_until(self, action, stopped):\n"
                "        ticks = 0\n"
                "        for _ in range(action['steps']):\n"
                "            if stopped(): break\n"
                "            time.sleep(0.015)\n"
                "            ticks += super().step({**action, 'steps': 1})\n"
                "            if ticks == 1: Path(__file__).with_name('stepped').touch()\n"
                "        return ticks\n"
                "    def evaluate(self):\n"
                "        return {**super().evaluate(), 'ticks': self.ticks}\n"
                "def create_session(seed): return SlowSession(seed)\n"
            )

            with self.subTest("disconnect cuts an in-flight step and the next request still works"):
                trial = Trial(lambda seed: ProcessSession(work, seed, 5, 4), 42, Budget(10))
                with RobotServer(("127.0.0.1", 0), trial) as server:
                    serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
                    serving.start()
                    try:
                        client = RobotClient(f"http://127.0.0.1:{server.server_port}", timeout=5)
                        with closing(http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
                            conn.request("POST", "/submit", body=json.dumps({"actions": [wait(120)]}),
                                         headers={"Content-Type": "application/json"})
                            until = time.monotonic() + 2
                            while not stepped.exists() and time.monotonic() < until:
                                time.sleep(.01)
                            self.assertTrue(stepped.exists())
                        # The next action waits for the disconnected request to commit its partial ticks.
                        partial = client.submit([move()])["executed_steps"] - 1
                        self.assertGreater(partial, 0)
                        self.assertLess(partial, 120)
                        verdict = trial.finalize()
                        self.assertEqual(verdict["evaluation"]["ticks"], partial + 1)
                        self.assertEqual(verdict["journal"][0]["physics_ticks"], partial)
                    finally:
                        server.shutdown()
                        serving.join()
                        trial.close()

            with self.subTest("deadline yields a scorable prefix"):
                trial = Trial(lambda seed: ProcessSession(work, seed, 5, 4), 42, Budget(1))
                try:
                    trial.submit({"actions": [move()]})
                    response = trial.submit({"actions": [wait(120)]})
                    self.assertEqual(response["termination_reason"], "wall_clock")
                    verdict = trial.finalize()
                    self.assertEqual(verdict["termination_reason"], "wall_clock")
                    self.assertGreater(verdict["journal"][1]["physics_ticks"], 0)
                    self.assertLess(verdict["journal"][1]["physics_ticks"], 120)
                    self.assertEqual(verdict["evaluation"]["ticks"], verdict["usage"]["physics_steps"])
                    result = work / "scored.json"
                    result.write_text(json.dumps(verdict))
                    self.assertEqual(reward(result), "1\n")
                finally:
                    trial.close()

    def test_worker_step_deadline_excludes_rendering_inside_the_step(self):
        harbor = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=harbor, prefix=".labatlas-api-test-") as tmp:
            work = Path(tmp)
            (work / "harbor_bridge.py").write_text(
                "from time import sleep\n"
                "from tests.test_runtime import FakeSession\n"
                "from simbench.runtime.timing import render_phase\n"
                "class RenderingSession(FakeSession):\n"
                "    def step_until(self, action, stopped):\n"
                "        ticks = 0\n"
                "        for _ in range(action['steps']):\n"
                "            if stopped(): break\n"
                "            with render_phase():\n"
                "                with render_phase(): sleep(.3)\n"
                "            ticks += super().step({**action, 'steps': 1})\n"
                "        return ticks\n"
                "def create_session(seed): return RenderingSession(seed)\n"
            )
            meter = RenderMeter()
            factory = lambda seed: ProcessSession(work, seed, 5, 4, render_meter=meter)
            with closing(Trial(factory, 42, Budget(1), render_meter=meter)) as trial:
                status = trial.submit({"actions": [move(steps=4)]})
                self.assertEqual(status["executed_steps"], 4)
                self.assertGreater(status["remaining_time_s"], 0)
                self.assertGreaterEqual(status["render_seconds"], 1.2)
                report = trial.finalize()
                self.assertLess(report["usage"]["charged_wall_seconds"], 1)
                self.assertTrue(report["evaluation"]["success"])

    def _wait_for(self, path, process):
        until = time.monotonic() + 12
        while not path.exists() and time.monotonic() < until and process.poll() is None:
            time.sleep(.05)
        self.assertTrue(path.exists(), f"{path.name} absent, process exit {process.poll()}")


if __name__ == "__main__":
    unittest.main()
