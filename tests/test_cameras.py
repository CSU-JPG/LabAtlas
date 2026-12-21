"""Offline calibrated-camera API, transport and MCP artifact checks."""
import base64
import http.client
from importlib.util import find_spec
import json
from pathlib import Path
import struct
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from simbench.runtime.cameras import FREE_CAMERA, CameraUnavailable, _affine_pose, _capture, recording_settings
from simbench.runtime.camera_wire import CAMERA_ORDER, DEPTH_META, DEPTH_BYTES, SIZE, WRIST_CAMERAS
from simbench.client import RobotClient
from simbench.runtime.core import Budget, Trial
from simbench.runtime.server import RobotServer
from tests.test_runtime import FakeSession, move, wait
from simbench.runtime.worker import ProcessSession


ROOT = Path(__file__).resolve().parents[1]
K = [[600., 0., 256.], [0., 600., 256.], [0., 0., 1.]]
EX = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]
GL = [[1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., 0.], [0., 0., 0., 1.]]
POSE = {"intrinsic_cv": K, "extrinsic_cv": EX, "cam2world_gl": GL, "image_size": SIZE}


def chunk(tag, payload):
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag+payload))


TEST_PNG = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", *SIZE, 8, 2, 0, 0, 0))
          + chunk(b"IDAT", zlib.compress(bytes((SIZE[0] * 3 + 1) * SIZE[1]))) + chunk(b"IEND", b""))
DEPTH = struct.pack("<ff", 0, 1.5) + bytes(DEPTH_BYTES-8)


@unittest.skipUnless(find_spec("numpy"), "Camera transform tests require numpy")
class CameraTransformTests(unittest.TestCase):
    def test_free_camera_rejects_a_black_frame(self):
        import numpy as np

        session = SimpleNamespace(stage=None, cameras={FREE_CAMERA: "/Orbit"})
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        options = dict(trace=None, render_step=None, warmup_subframes=2,
                       resolution=(2, 2), isolated_products={})
        with patch("simbench.runtime.cameras._render_frame", return_value=(frame, None)), \
                patch("simbench.runtime.cameras.matrices", return_value={}), \
                patch("simbench.runtime.cameras._png", return_value=b"image"):
            with self.assertRaisesRegex(CameraUnavailable, "black frame"):
                _capture(session, FREE_CAMERA, "none", **options)
            frame[0, 0, 0] = 1
            self.assertEqual(_capture(session, FREE_CAMERA, "none", **options)["data_b64"],
                             base64.b64encode(b"image").decode())

    def test_native_app_uses_48_bounces_when_the_task_omits_limits(self):
        from simbench.workcell.native_session import open_app

        isaacsim = SimpleNamespace(SimulationApp=lambda options: options)
        with patch.dict("sys.modules", {"isaacsim": isaacsim}):
            defaults = open_app(render_settings=recording_settings({"render": {"/rtx/post/tonemap/filmIso": 232.32}}))
            overrides = open_app(render_settings=recording_settings({"recording_settings": {
                "/rtx/rtpt/maxBounces": 16,
                "/rtx/rtpt/maxSpecularAndTransmissionBounces": 16,
            }}))
        self.assertEqual((defaults["max_bounces"], defaults["max_specular_transmission_bounces"]), (48, 48))
        self.assertEqual((overrides["max_bounces"], overrides["max_specular_transmission_bounces"]), (16, 16))

    def test_link_mount_roundoff_is_canonicalized(self):
        transform = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0.06, -0.06, 0.015, 1.0000000000000002],
        ]
        self.assertEqual(_affine_pose(transform)[3].tolist(), [0, 0, 0, 1])
        transform[2][3] = 0.01
        with self.assertRaisesRegex(RuntimeError, "not affine"):
            _affine_pose(transform)


class RecordingSettingsTests(unittest.TestCase):
    def test_frozen_task_render_profiles(self):
        old = {"/rtx/rtpt/maxBounces": 48}
        current = {"/rtx/rtpt/maxBounces": 16}
        self.assertEqual(recording_settings({"render": old, "use_recording_render": True}), old)
        self.assertEqual(recording_settings({"render": old}), old)
        self.assertEqual(recording_settings({"render": old, "use_recording_render": False}), {})
        self.assertEqual(recording_settings({"render": old, "recording_settings": current}), current)
        self.assertEqual(recording_settings({"render": old, "recording_settings": {}}), {})
        self.assertEqual(recording_settings({}), {})


class CalibratedSession(FakeSession):
    def __init__(self, seed):
        super().__init__(seed)
        self.captures = []
        self.invalid = None

    def spec(self):
        config = super().spec()
        mount = {"type":"static", "extrinsic_cv": EX, "cam2world_gl": GL}
        link = {"type":"link", "parent_link":"right_hand", "link_T_cam_cv": GL}
        return {**config, "physics_hz": 240, "linear_joint_targets": True, "cameras": list(CAMERA_ORDER),
                "default_cameras": list(CAMERA_ORDER),
                "free_camera": {"intrinsic_cv": K},
                "camera_calibration": {key: {"intrinsic_cv":K,"image_size":SIZE,"depth":True,
                                             "depth_range_m":[0.01,5.],"mount":link if key in WRIST_CAMERAS else mount}
                                       for key in CAMERA_ORDER}}

    def observe(self, camera=None, *, depth="none"):
        record = super().observe()
        if camera is not None:
            self.captures.append((camera, depth, self.ticks))
            item = {**POSE, "mime_type":"image/png", "data_b64":base64.b64encode(TEST_PNG).decode()}
            if depth == "last":
                d = (struct.pack("<f", float("nan")) + DEPTH[4:]) if self.invalid == "depth" else DEPTH
                item["depth"] = {**DEPTH_META, "data_b64":base64.b64encode(d).decode()}
            if self.invalid == "truth":
                item["hidden_seed"] = self.seed
            record["camera"] = {camera: item}
        return record

    def inspect_camera(self, view):
        if self.invalid == "orbit":
            raise CameraUnavailable("Blocked orbit position")
        self.captures.append(("free_camera", "none", self.ticks))
        return {**POSE, "mime_type": "image/png", "data_b64": base64.b64encode(TEST_PNG).decode()}


class CameraAPITests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.trial = Trial(CalibratedSession, 5, Budget(wall_seconds=1, max_images=12), lambda: self.now)
        self.addCleanup(self.trial.close)
        self.server = RobotServer(("127.0.0.1", 0), self.trial)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval":0.02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.server.shutdown)
        self.robot = RobotClient(f"http://127.0.0.1:{self.server.server_port}", timeout=5, use_proxy=False)

    def test_free_camera_has_an_independent_budget_across_reset(self):
        self.trial.budget = Budget(wall_seconds=1, max_images=3, resets=1, max_free_images=2)
        view = {"azimuth_deg": 270, "elevation_deg": 30, "distance_m": 1.}
        self.assertNotIn("free_camera", self.robot.spec()["default_cameras"])
        with self.assertRaisesRegex(RuntimeError, "outside the ranges"):
            self.robot.inspect_camera(**{**view, "distance_m": .01})
        self.assertEqual(self.robot.status()["remaining_free_images"], 2)
        snap = self.robot.inspect_camera(**view)
        self.assertEqual((snap["physics_steps"], snap["sim_time_s"]), (0, 0))
        self.assertEqual(snap["camera"]["free_camera"]["data"], TEST_PNG)
        self.assertEqual(snap["camera"]["free_camera"]["cam2world_gl"], GL)
        self.assertEqual(self.robot.status()["remaining_fixed_images"], 1)
        self.robot.reset()
        self.assertEqual(self.robot.status()["remaining_free_images"], 1)
        extra = self.robot.inspect_camera(**view)
        self.assertEqual(extra["camera"]["free_camera"]["data"], TEST_PNG)
        with self.assertRaisesRegex(RuntimeError, "Free camera image budget exhausted"):
            self.robot.inspect_camera(**view)
        self.robot.observe(cameras=[CAMERA_ORDER[0]])
        with self.assertRaisesRegex(RuntimeError, "Image budget exhausted"):
            self.robot.observe(cameras=[CAMERA_ORDER[0]])
        report = self.trial.finalize()
        self.assertEqual([report["usage"][key] for key in ("images", "fixed_images", "free_images")], [3, 1, 2])

    def test_blocked_free_camera_view_keeps_the_trial_running(self):
        self.trial.budget = Budget(wall_seconds=1, max_images=3, max_free_images=2)
        self.trial.backend.invalid = "orbit"
        with self.assertRaisesRegex(RuntimeError, "422"):
            self.robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.)
        self.assertEqual(self.robot.status()["remaining_free_images"], 1)
        self.assertFalse(self.robot.status()["done"])
        self.assertEqual(self.robot.observe(cameras=[CAMERA_ORDER[0]])["physics_steps"], 0)

    def test_sequence_samples_one_physics_state_per_timestamp_and_budgets_up_front(self):
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.robot.observe(seconds=0.5, video_fps=8)
        self.assertFalse(self.trial.backend.captures)
        self.assertEqual(self.robot.status()["executed_steps"], 0)

        result = self.robot.observe(seconds=0.25, video_fps=8)
        self.assertEqual([frame["physics_steps"] for frame in result["frames"]], [0, 30, 60])
        self.assertEqual([frame["sim_time_s"] for frame in result["frames"]], [0, 0.125, 0.25])
        self.assertEqual([list(frame["camera"]) for frame in result["frames"]], [list(CAMERA_ORDER)] * 3)
        self.assertEqual([tick for _, _, tick in self.trial.backend.captures], [0] * 4 + [30] * 4 + [60] * 4)
        self.assertEqual(self.robot.status()["remaining_images"], 0)
        self.assertEqual(self.robot.status()["executed_steps"], 60)

    def test_submit_samples_inside_one_interpolated_action_with_depth(self):
        action = {"type": "joint_position", "steps": 60, "positions_rad": {"j0": .5}, "interpolate": "linear"}
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.robot.submit([action], cameras=list(CAMERA_ORDER), video_fps=8, depth="frames")
        self.assertEqual(self.robot.status()["executed_steps"], 0)
        self.assertEqual(self.trial.backend.captures, [])
        with patch.object(self.trial.backend, "step", wraps=self.trial.backend.step) as step:
            result = self.robot.submit([action], cameras=["camera_1"], video_fps=8, depth="frames")
        self.assertEqual(result["executed_rows"], 1)
        self.assertEqual(result["executed_steps"], 60)
        self.assertEqual([call.args[0]["_ramp"] for call in step.call_args_list], [[0, 60], [30, 60]])
        self.assertEqual([frame["physics_steps"] for frame in result["frames"]], [0, 30, 60])
        self.assertEqual([frame["camera"]["camera_1"]["depth"]["data"] for frame in result["frames"]], [DEPTH] * 3)
        self.assertEqual(self.robot.status()["remaining_images"], 6)
        self.assertEqual(self.trial.journal, [{"action": action, "physics_ticks": 60, "state": "executed"}])

    def test_sampled_submit_preserves_partial_result_at_deadline(self):
        observe = self.trial.backend.observe

        def capture(camera=None, *, depth="none"):
            image = observe(camera, depth=depth)
            if self.trial.backend.ticks:
                self.now = 1
            return image

        with patch.object(self.trial.backend, "observe", side_effect=capture):
            result = self.robot.submit([wait(60)], cameras=["camera_1"], video_fps=8)
        self.assertEqual(result["executed_steps"], 30)
        self.assertEqual(result["termination_reason"], "wall_clock")
        self.assertEqual([frame["physics_steps"] for frame in result["frames"]], [0])
        self.assertEqual(self.trial.journal[-1]["physics_ticks"], 30)
        self.assertIsNotNone(self.trial.finalize()["evaluation"])

    def _disconnect_during_capture(self, payload):
        entered, released = threading.Event(), threading.Event()
        observe = self.trial.backend.observe

        def capture(camera=None, *, depth="none"):
            entered.set()
            if not released.wait(3):
                raise RuntimeError("Test did not release camera")
            return observe(camera, depth=depth)

        self.trial.backend.observe = capture
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request("POST", "/observe",
                               body=json.dumps(payload),
                               headers={"Content-Type": "application/json"})
            self.assertTrue(entered.wait(3))
            connection.close()
        finally:
            released.set()
            connection.close()

    def test_disconnected_watch_never_starts_the_next_physics_step(self):
        self._disconnect_during_capture({"cameras": ["camera_1"], "seconds": .5, "video_fps": 8})
        self.assertEqual(self.robot.status()["executed_steps"], 0)
        self.assertEqual(len(self.trial.backend.captures), 1)

    def test_disconnected_snapshot_does_not_capture_or_charge_following_views(self):
        self._disconnect_during_capture({"cameras": list(CAMERA_ORDER)})
        self.assertEqual(self.robot.status()["remaining_images"], 11)
        self.assertEqual(len(self.trial.backend.captures), 1)

    def test_camera_unavailable_at_deadline_preserves_evaluation(self):
        self.robot.submit([move()])

        def unavailable(*args, **kwargs):
            self.now = 1
            raise CameraUnavailable("synthetic readback failure")

        self.trial.backend.observe = unavailable
        with self.assertRaisesRegex(RuntimeError, "409"):
            self.robot.observe(cameras=["camera_1"])
        result = self.trial.finalize()
        self.assertEqual(result["termination_reason"], "wall_clock")
        self.assertEqual(result["usage"]["physics_steps"], 1)
        self.assertTrue(result["evaluation"]["success"])

    def test_watch_deadline_after_a_frame_preserves_score_and_completed_ticks(self):
        self.robot.submit([{"type": "joint_position", "steps": 1, "positions_rad": {"j0": 0.4}}])
        observe = self.trial.backend.observe

        def capture(camera=None, *, depth="none"):
            image = observe(camera, depth=depth)
            if self.trial.backend.ticks > 1:
                self.now = 1
            return image

        self.trial.backend.observe = capture
        with self.assertRaisesRegex(RuntimeError, "409"):
            self.robot.observe(cameras=["camera_1"], seconds=.5, video_fps=8)
        result = self.trial.finalize()
        self.assertEqual(result["termination_reason"], "wall_clock")
        self.assertEqual(result["usage"]["physics_steps"], 31)
        self.assertTrue(result["evaluation"]["success"])

    def test_same_step_calibration_depth_binary_and_budget(self):
        spec = self.robot.spec()
        self.assertEqual(spec["default_cameras"], list(CAMERA_ORDER))
        self.assertEqual(spec["camera_calibration"]["wrist_cam"]["mount"]["parent_link"], "right_hand")
        self.robot.submit([wait(2)])
        a = self.robot.observe(cameras=list(CAMERA_ORDER))
        self.assertEqual(a["physics_steps"], 2)
        self.assertEqual(list(a["camera"]), list(CAMERA_ORDER))
        self.assertEqual(self.robot.status()["remaining_images"], 8)
        b = self.robot.observe(depth="last")
        self.assertEqual(b["physics_steps"], 2)
        self.assertEqual([x[2] for x in self.trial.backend.captures], [2] * 8)
        for frame in b["camera"].values():
            self.assertEqual(frame["data"], TEST_PNG)
            self.assertEqual(frame["image_size"], SIZE)
            self.assertEqual(frame["extrinsic_cv"], EX)
            dep = frame["depth"]
            self.assertEqual(dep["shape"], SIZE[::-1])
            self.assertEqual(struct.unpack("<ff", dep["data"][:8]), (0.0, 1.5))
        self.assertEqual(self.robot.status()["remaining_images"], 0)
        with self.assertRaisesRegex(RuntimeError, "429"):
            self.robot.observe(cameras=["camera_1"])
        self.assertEqual(len(self.trial.backend.captures), 8)
        self.assertEqual(self.robot.status()["executed_steps"], 2)

    def test_invalid_request_no_render_no_charge_and_legacy(self):
        self.assertNotIn("camera", self.robot.observe())
        self.assertEqual(self.robot.observe(cameras=[])["camera"], {})
        for request in (
            {"cameras":["camera_1","camera_1"]},
            {"cameras":["hidden"]}, {"seconds":0.001},
            {"seconds":False}, {"depth":"frames"}, {"cameras":[],"depth":"last"},
        ):
            with self.subTest(request=request), self.assertRaisesRegex(RuntimeError, "400"):
                self.robot._request("/observe", request)
        self.assertEqual(self.robot.status()["remaining_images"], 12)
        self.assertEqual(self.trial.backend.captures, [])
        self.assertEqual(self.robot.observe(camera="camera_1")["camera"]["camera_1"]["data"], TEST_PNG)

    def test_invalid_depth_or_truth_in_bridge_returns_generic_error(self):
        for index, mode in enumerate(("depth", "truth")):
            if index:
                self.trial.reason = None  # independent synthetic failure cases
            self.trial.backend.invalid = mode
            with self.assertLogs("simbench.runtime.core", level="ERROR") as diagnostics:
                with self.assertRaisesRegex(RuntimeError, "503: Simulator operation failed") as public:
                    self.robot.observe(cameras=["camera_1"], depth="last")
            self.assertEqual(str(public.exception), "Robot API HTTP 503: Simulator operation failed")
            self.assertIn("camera=camera_1 depth=last phase=frame_validation", diagnostics.output[0])
            self.assertIn("Invalid camera", diagnostics.output[0])


class CameraWorkerTests(unittest.TestCase):
    def test_worker_survives_a_camera_failure_but_not_physics_drift(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".camera-ipc-test-") as tmp:
            path = Path(tmp)
            (path / "harbor_bridge.py").write_text(
                "from simbench.runtime.cameras import CameraUnavailable, RenderChangedPhysics\n"
                "from tests.test_cameras import CalibratedSession\n"
                "class BrokenCamera(CalibratedSession):\n"
                "    def observe(self, camera=None, *, depth='none'):\n"
                "        if depth == 'last':\n"
                "            raise CameraUnavailable('synthetic AOV failure')\n"
                "        raise RenderChangedPhysics('synthetic physics drift')\n"
                "def create_session(seed): return BrokenCamera(seed)\n"
            )
            trial = Trial(lambda seed: ProcessSession(path, seed, 5, 3), 8)
            try:
                trial.submit({"actions": [move()]})
                with self.assertRaisesRegex(RuntimeError, "camera is temporarily unavailable"):
                    trial.backend.observe("wrist_cam", depth="last")
                self.assertTrue(trial.backend.evaluate()["success"])
                with self.assertRaisesRegex(RuntimeError, "Worker operation failed"):
                    trial.backend.observe("wrist_cam", depth="none")
            finally:
                trial.close()

    def test_depth_keyword_through_actual_trusted_worker(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".camera-ipc-test-") as tmp:
            path = Path(tmp)
            (path/"harbor_bridge.py").write_text("from tests.test_cameras import CalibratedSession\n"
                                                "def create_session(seed): return CalibratedSession(seed)\n")
            worker = ProcessSession(path, 8, 5, 3)
            try:
                self.assertEqual(worker.spec()["default_cameras"], list(CAMERA_ORDER))
                info = worker.observe("wrist_cam", depth="last")["camera"]["wrist_cam"]
                self.assertEqual(base64.b64decode(info["depth"]["data_b64"]), DEPTH)
            finally:
                worker.close()


if __name__ == "__main__":
    unittest.main()
