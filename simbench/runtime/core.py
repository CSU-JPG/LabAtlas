"""Frame validation and independent per-trial budgets for the trusted service."""
import base64
import binascii
import logging
import math
import re
import struct
import time
from dataclasses import asdict, dataclass
from threading import Event, RLock, Thread

from .cameras import CameraUnavailable, FREE_CAMERA, ORBIT_RANGES
from .timing import RenderMeter
from .trajectory import TrajectoryRecorder
from .camera_wire import (
    DEPTH_BYTES, MAX_CAMERAS, MAX_HEADER, MAX_PNG, MAX_SEQUENCE, MAX_SEQUENCE_FRAMES,
    SIZE, bridge_frame, camera_calibration, encode_action_sequence, encode_snapshot, pinhole,
)


MAX_WATCH_S = 30
WATCH_FPS = 6


class RequestError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class BackendError(RuntimeError):
    pass


@dataclass(frozen=True)
class Budget:
    wall_seconds: int = 1800
    max_steps: int = 3000
    max_images: int = 100
    resets: int = 0
    max_free_images: int = 0

    @property
    def max_fixed_images(self):
        return self.max_images - self.max_free_images

    def __post_init__(self):
        if any(type(n) is not int for n in asdict(self).values()):
            raise ValueError("Budgets must be integers")
        if (min(self.resets, self.max_free_images, self.max_fixed_images) < 0
                or min(self.wall_seconds, self.max_steps) < 1):
            raise ValueError("Invalid budget")


def exact_dict(value, required, optional=()):
    return isinstance(value, dict) and set(required) <= value.keys() <= set(required) | set(optional)


def number(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def vector(value, size):
    return isinstance(value, list) and len(value) == size and all(number(v) for v in value)


def tcp_pose(value):
    return (exact_dict(value, ("position_m", "quaternion_wxyz"))
            and vector(value["position_m"], 3) and vector(value["quaternion_wxyz"], 4)
            and abs(sum(v*v for v in value["quaternion_wxyz"]) - 1) <= 1e-3)


def joint_vector(value, names, limits):
    return vector(value, len(names)) and all(
        limits[joint][0] <= angle <= limits[joint][1] for joint, angle in zip(names, value)
    )


def name(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value) is not None


def label(value):
    return isinstance(value, str) and 0 < len(value) <= 4000


def safe_spec(raw):
    """Bridge authors must review descriptive strings; other fields use fixed schema."""
    if not isinstance(raw, dict):
        raise BackendError("Invalid adapter spec")
    task, description = raw.get("task_id"), raw.get("description")
    joints = raw.get("joint_limits_rad")
    instruments, cameras = raw.get("instruments", {}), raw.get("cameras", [])
    if not (name(task) and label(description) and isinstance(joints, dict)
            and all(name(k) and vector(v, 2) and v[0] <= v[1] for k, v in joints.items())
            and isinstance(instruments, dict)
            and all(name(k) and label(v) for k, v in instruments.items())
            and isinstance(cameras, list) and all(name(v) for v in cameras)
            and len(cameras) == len(set(cameras))):
        raise BackendError("Invalid adapter spec")
    try:
        calibration = camera_calibration(raw, cameras)
    except ValueError as exc:
        raise BackendError(str(exc)) from None
    free_camera = raw.get("free_camera")
    if free_camera is not None and not (
        exact_dict(free_camera, ("intrinsic_cv",)) and pinhole(free_camera["intrinsic_cv"])
        and FREE_CAMERA not in cameras
    ):
        raise BackendError("Invalid free camera calibration")
    velocity = raw.get("joint_velocity_limits_rad_s", {})
    if not isinstance(velocity, dict) or any(k not in joints or not number(v) or v <= 0 for k, v in velocity.items()):
        raise BackendError("Invalid joint velocity limits")
    grippers = raw.get("gripper_limits_m", {})
    if not isinstance(grippers, dict) or any(
            k not in ("left", "right") or not vector(v, 2) or v[0] > v[1]
            for k, v in grippers.items()):
        raise BackendError("Invalid gripper limits")
    grip_velocity = raw.get("gripper_velocity_limits_m_s", {})
    if not isinstance(grip_velocity, dict) or any(
            k not in grippers or not number(v) or v <= 0 for k, v in grip_velocity.items()):
        raise BackendError("Invalid gripper velocity limits")
    grip_effort = raw.get("gripper_effort_limits_n", {})
    if not isinstance(grip_effort, dict) or any(
            side not in grippers or not vector(bounds, 2) or not bounds[0] <= 0 <= bounds[1]
            for side, bounds in grip_effort.items()):
        raise BackendError("Invalid gripper effort limits")
    robot = raw.get("robot")
    if robot is not None and not (exact_dict(robot, ("tcp_frame", "tcp_reference_frame"))
                                  and name(robot["tcp_frame"]) and robot["tcp_reference_frame"] == "world"):
        raise BackendError("Invalid robot frame metadata")
    rate = raw.get("physics_hz")
    if rate is not None and (type(rate) is not int or not 1 <= rate <= 10000):
        raise BackendError("Invalid physics frequency")
    arms = raw.get("kinematics_joints")
    if arms is not None and (
        not isinstance(arms, dict) or not arms
        or any(side not in ("left", "right") or not isinstance(names, list) or not names
               or any(not isinstance(j, str) or j not in joints for j in names)
               or len(set(names)) != len(names) for side, names in arms.items())
    ):
        raise BackendError("Invalid kinematics joint layout")
    profiles = raw.get("drive_profiles", {})
    if not isinstance(profiles, dict) or any(not name(k) or not label(v) for k, v in profiles.items()):
        raise BackendError("Invalid drive profiles")
    tools = raw.get("tool_controls", {})
    if not isinstance(tools, dict) or any(
            not name(key) or not vector(bounds, 2) or not 0 <= bounds[0] <= bounds[1]
            for key, bounds in tools.items()):
        raise BackendError("Invalid tool control limits")
    duration = {"steps": [1, 120]}
    if rate is not None:
        duration["seconds"] = {
            "range": [1 / rate, 120 / rate],
            "rule": "Supply either steps or seconds. Seconds must align with the physics tick.",
        }
    return {
        **({"robot": robot} if robot is not None else {}),
        **({"physics_hz": rate} if rate is not None else {}),
        **({"watch": {"max_seconds": MAX_WATCH_S, "default_video_fps": min(WATCH_FPS, rate),
                      "max_video_fps": min(30, rate), "max_frames": MAX_SEQUENCE_FRAMES,
                      "max_response_bytes": MAX_SEQUENCE,
                      "depth_modes": ["none", "last", "frames"]}} if rate and calibration else {}),
        **({"kinematics": {"frame": "world", "quaternion_order": "wxyz",
                          "joint_names": arms}} if arms is not None else {}),
        "task_id": task,
        "description": description,
        "joint_limits_rad": joints,
        **({"joint_velocity_limits_rad_s": velocity} if velocity else {}),
        **({"gripper_limits_m": grippers} if grippers else {}),
        **({"gripper_velocity_limits_m_s": grip_velocity} if grip_velocity else {}),
        "instruments": instruments,
        "cameras": cameras,
        **calibration,
        **({"free_camera": {**free_camera, "image_size": SIZE, **ORBIT_RANGES}} if free_camera else {}),
        "depth": any(item["depth"] for item in calibration.get("camera_calibration", {}).values()),
        **({"depth_contract": {"modes": ["none", "last"], "default": "none",
                              "kind": "z-depth", "unit": "m", "invalid": 0,
                              "dtype": "<f4"}} if calibration else {}),
        **({"submit_capture": {"fields": ["cameras", "video_fps", "depth"],
                               "depth_modes": ["none", "last", "frames"]}} if rate and calibration else {}),
        "actions": {
            "wait": duration,
            "joint_position": {
                "positions_rad": ("Map from joint name to bounded radians; may be omitted when commanding a gripper"
                                  if grippers else "Nonempty map from joint name to bounded radians"),
                **duration,
                **({"interpolate": ["hold", "linear"]} if raw.get("linear_joint_targets") is True else {}),
                **({"drive_profile": profiles} if profiles else {}),
                **({"gripper_effort_n": grip_effort} if grip_effort else {}),
                **({"tool_control": {"volume_ml_by_operation": tools}} if tools else {}),
                **({"grippers_m": ("Optional side-to-travel map in meters, scalar or two finger targets"
                                   if grip_velocity else "Optional map from declared side to per-finger travel in meters")}
                   if grippers else {}),
                **({"velocity_rad_s": "Optional feed-forward on targeted joints with declared limits"} if velocity else {}),
                **({"gripper_velocity_m_s": "Optional feed-forward on targeted grippers in meters/second"}
                   if grip_velocity else {}),
            },
        },
        "observation": {
            "proprio": {
                "joint_pos": "radians", "joint_vel": "radians/second", "gripper_opening": "meters when available",
                **({
                    "joint_targets_rad": "Controller position targets (radians) by arm joint",
                    "joint_effort_readback_nm": "Isaac joint effort readback (N m) by arm joint; not a full torque estimate",
                    "gripper_targets_m": "Controller position targets (meters per finger) by arm",
                } if raw.get("linear_joint_targets") is True else {}),
            },
            "tcp_pose": {"position_m": "world xyz meters", "quaternion_wxyz": "world orientation wxyz"},
            **({"tcp_poses": "Tool-center poses by arm; same units as tcp_pose",
                "gripper_openings_m": "Distance between fingertips by arm"} if arms is not None else {}),
            "instrument": "Declared scalar readouts only",
            "camera": ("Calibrated same-step snapshots; RGB PNG, optional camera z-depth"
                       if calibration else "Opt-in PNG; one image per request; no depth"),
        },
    }


def safe_observation(raw, spec, camera):
    if not exact_dict(raw, (), ("proprio", "tcp_pose", "tcp_poses", "instrument", "camera")):
        raise BackendError("Invalid public observation")
    proprio = raw.get("proprio", {})
    if not exact_dict(proprio, (), (
        "joint_pos", "joint_vel", "gripper_opening", "gripper_openings_m",
        "joint_targets_rad", "joint_effort_readback_nm", "gripper_targets_m",
    )):
        raise BackendError("Invalid proprioception")
    if "gripper_opening" in proprio and not number(proprio["gripper_opening"]):
        raise BackendError("Invalid gripper opening")
    for key in ("joint_pos", "joint_vel", "joint_targets_rad", "joint_effort_readback_nm"):
        values = proprio.get(key, {})
        if not isinstance(values, dict) or any(k not in spec["joint_limits_rad"] or not number(v) for k, v in values.items()):
            raise BackendError("Invalid joint readout")
    if "tcp_pose" in raw and not tcp_pose(raw["tcp_pose"]):
        raise BackendError("Invalid TCP pose")
    arms = spec.get("kinematics", {}).get("joint_names", {})
    if "tcp_poses" in raw and (not arms or not exact_dict(raw["tcp_poses"], arms)
                               or not all(tcp_pose(pose) for pose in raw["tcp_poses"].values())):
        raise BackendError("Invalid per-arm TCP poses")
    if "gripper_openings_m" in proprio:
        openings = proprio["gripper_openings_m"]
        if not arms or not exact_dict(openings, arms) or not all(number(v) for v in openings.values()):
            raise BackendError("Invalid per-arm gripper readings")
    if "gripper_targets_m" in proprio:
        targets = proprio["gripper_targets_m"]
        if not arms or not exact_dict(targets, arms) or not all(vector(pair, 2) for pair in targets.values()):
            raise BackendError("Invalid per-arm gripper targets")
    instrument = raw.get("instrument", {})
    if not isinstance(instrument, dict) or any(k not in spec["instruments"] or not number(v) for k, v in instrument.items()):
        raise BackendError("Invalid instrument readout")
    image = None
    if "camera" in raw:
        if camera is None or not exact_dict(raw["camera"], (camera,)):
            raise BackendError("Unexpected camera output")
        item = raw["camera"][camera]
        if not (exact_dict(item, ("mime_type", "data_b64")) and item["mime_type"] == "image/png"
                and isinstance(item["data_b64"], str) and len(item["data_b64"]) <= 8_000_000):
            raise BackendError("Invalid camera output")
        try:
            image = base64.b64decode(item["data_b64"], validate=True)
        except (ValueError, binascii.Error):
            raise BackendError("Invalid camera encoding") from None
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise BackendError("Invalid camera PNG")
    if camera is not None and image is None:
        raise BackendError("Camera did not produce an image")
    return {k: v for k, v in raw.items() if k != "camera"}, image


def bounded_gripper(value, low, high, *, pair=False):
    if pair and isinstance(value, list):
        return len(value) == 2 and all(number(item) and low <= item <= high for item in value)
    return number(value) and low <= value <= high


def check_actions(actions, spec):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 64:
        raise RequestError("actions must contain between 1 and 64 entries")
    normalized = []
    for action in actions:
        if not isinstance(action, dict):
            raise RequestError("Each action must be an object")
        if "seconds" in action:
            rate = spec.get("physics_hz")
            seconds = action["seconds"]
            if "steps" in action or not rate or not number(seconds) or not 0 < seconds <= 120 / rate:
                raise RequestError("Supply either steps or a supported duration in seconds")
            ticks = round(seconds * rate)
            if not math.isclose(seconds * rate, ticks, rel_tol=0, abs_tol=1e-7):
                raise RequestError("Duration must be a whole number of physics steps")
            action = {key: value for key, value in action.items() if key != "seconds"}
            action["steps"] = ticks
        kind, ticks = action.get("type"), action.get("steps")
        if type(ticks) is not int or not 1 <= ticks <= 120:
            raise RequestError("steps must be an integer from 1 to 120")
        if kind == "wait":
            if not exact_dict(action, ("type", "steps")):
                raise RequestError("Unexpected wait fields")
        elif kind == "joint_position":
            if not exact_dict(action, ("type", "steps"),
                              ("positions_rad", "velocity_rad_s", "grippers_m", "gripper_velocity_m_s", "interpolate",
                               "drive_profile", "tool_control", "gripper_effort_n")):
                raise RequestError("Invalid joint_position fields")
            if "interpolate" in action and action["interpolate"] not in spec.get("actions", {}).get(
                "joint_position", {}
            ).get("interpolate", ()):
                raise RequestError("Unsupported interpolation")
            if "drive_profile" in action:
                profile = action["drive_profile"]
                profiles = spec.get("actions", {}).get("joint_position", {}).get("drive_profile", {})
                if not isinstance(profile, str) or profile not in profiles:
                    raise RequestError("Unknown drive profile")
            if "tool_control" in action:
                tool = action["tool_control"]
                choices = spec.get("actions", {}).get("joint_position", {}).get("tool_control", {})
                if (not exact_dict(tool, ("operation", "volume_ml"))
                        or not isinstance(tool["operation"], str)
                        or tool["operation"] not in choices.get("volume_ml_by_operation", {})
                        or not bounded_gripper(tool["volume_ml"], *choices["volume_ml_by_operation"][tool["operation"]])):
                    raise RequestError("Unknown tool operation or out-of-range volume")
            positions = action.get("positions_rad", {})
            grippers = action.get("grippers_m", {})
            grip_velocity_limits = spec.get("gripper_velocity_limits_m_s", {})
            if "grippers_m" in action:
                limits = spec.get("gripper_limits_m", {})
                if not isinstance(grippers, dict) or not grippers or any(
                        k not in limits or not bounded_gripper(v, *limits[k], pair=k in grip_velocity_limits)
                        for k, v in grippers.items()):
                    raise RequestError("Unknown or out-of-range gripper, or empty grippers_m")
            if "gripper_effort_n" in action:
                efforts = action["gripper_effort_n"]
                bounds = spec.get("actions", {}).get("joint_position", {}).get("gripper_effort_n", {})
                if not isinstance(efforts, dict) or not efforts or any(
                        side not in bounds or not number(value) or not bounds[side][0] <= value <= bounds[side][1]
                        for side, value in efforts.items()):
                    raise RequestError("Unknown or out-of-range gripper effort")
            if "gripper_velocity_m_s" in action:
                feed = action["gripper_velocity_m_s"]
                if not isinstance(feed, dict) or not feed or any(
                        k not in grippers or k not in grip_velocity_limits or not bounded_gripper(
                            v, -grip_velocity_limits[k], grip_velocity_limits[k], pair=True)
                        for k, v in feed.items()):
                    raise RequestError("Unknown, untargeted or out-of-range gripper velocity")
            limits = spec["joint_limits_rad"]
            if not isinstance(positions, dict) or not (positions or grippers):
                raise RequestError("Supply a joint position map and/or declared grippers_m")
            if any(k not in limits or not number(v) or not limits[k][0] <= v <= limits[k][1] for k, v in positions.items()):
                raise RequestError("Unknown joint or out-of-range joint position")
            if "velocity_rad_s" in action:
                velocities = action["velocity_rad_s"]
                limits = spec.get("joint_velocity_limits_rad_s", {})
                if not isinstance(velocities, dict) or not velocities or any(
                        k not in positions or k not in limits or not number(v) or abs(v) > limits[k]
                        for k, v in velocities.items()):
                    raise RequestError("Unknown, untargeted, unsupported or out-of-range velocity")
        else:
            raise RequestError("Unknown action type")
        normalized.append(action)
    return normalized


class Trial:
    """One serialized session. Only trusted callers can finalize or access its backend."""

    def __init__(self, factory, seed, budget=Budget(), clock=time.monotonic, *,
                 reset_factory=None, trajectory_path=None, render_meter=None, emit=None):
        self.lock = RLock()
        self.ending = Event()
        self.reset_complete = Event()
        self.reset_complete.set()
        self.reset_factory = reset_factory
        self.factory, self.seed, self.budget = factory, seed, budget
        self.render_meter = render_meter if render_meter is not None else RenderMeter(clock)
        self.clock = self.render_meter.charged_now
        self.emit = emit
        self.backend = self.factory(seed)
        try:
            self.spec = safe_spec(self.backend.spec())
            if trajectory_path is not None and "physics_hz" not in self.spec:
                raise BackendError("Trajectory recording requires an actual physics_hz")
            self.trajectory = (TrajectoryRecorder(trajectory_path, self.spec["physics_hz"])
                               if trajectory_path is not None else None)
        except BaseException:
            self.backend.close()
            raise
        self.wall_start = self.render_meter.start_clock()
        self.wall_end = None
        self.agent_clock_started = False
        self.ticks = self.images = self.resets = self.actions = self.rejected = 0
        self.free_images = 0
        self.episode_start_step = 0
        self.reason = None
        self.journal = []
        self.result = None
        self._sample_trajectory()

    @property
    def deadline(self):
        return self.wall_start + self.budget.wall_seconds

    def start_agent_clock(self):
        with self.lock:
            if not self.agent_clock_started:
                self.wall_start = self.render_meter.start_clock()
                self.agent_clock_started = True
                self._event("trial_started", at=self.wall_start, physics_hz=self.spec.get("physics_hz"))

    def _event(self, name, *, at=None, **details):
        if self.emit is not None:
            self.emit(name, at=self.render_meter.clock() if at is None else at,
                      episode=self.resets, physics_step=self.ticks,
                      episode_step=self.ticks - self.episode_start_step, **details)

    def finish_agent_clock(self):
        if self.wall_end is None:
            self.wall_end = self.render_meter.clock()
        self.ending.set()

    def _wall_usage(self):
        now, credit, rendered = self.render_meter.snapshot(self.wall_end)
        elapsed = max(0., now - self.wall_start)
        return elapsed, min(elapsed, credit), min(elapsed, rendered)

    def _sample_trajectory(self):
        recorder = self.trajectory
        if recorder is None or recorder.failed or recorder.last == (self.resets, self.ticks):
            return
        try:
            observation, _ = safe_observation(self.backend.observe(None), self.spec, None)
            recorder.write(observation, self.resets, self.ticks, self.ticks - self.episode_start_step)
        except Exception:
            recorder.fail()

    def status_snapshot(self):
        elapsed, credit, rendered = self._wall_usage()
        remaining = self.budget.wall_seconds - (elapsed - credit)
        ticks, reason = self.ticks, self.reason
        if reason is None:
            if remaining <= 0:
                reason = "wall_clock"
            elif ticks >= self.budget.max_steps:
                reason = "steps"
        return {
            "done": reason is not None,
            "termination_reason": reason,
            "executed_steps": ticks,
            "remaining_steps": self.budget.max_steps - ticks,
            "remaining_images": self.budget.max_images - self.images - self.free_images,
            "remaining_fixed_images": self.budget.max_fixed_images - self.images,
            "remaining_free_images": self.budget.max_free_images - self.free_images,
            "remaining_resets": self.budget.resets - self.resets,
            "reset_in_progress": not self.reset_complete.is_set(),
            "remaining_time_s": max(0., remaining),
            "render_seconds": credit,
            "measured_render_seconds": rendered,
            "inference_timing": self.render_meter.inference_state(),
            "agent_clock_started": self.agent_clock_started,
        }

    def status(self):
        with self.lock:
            state = self.status_snapshot()
            self.reason = state["termination_reason"]
            return state

    def _active(self, disconnected=None, *, allow_final_frame=False):
        if disconnected is not None and disconnected():
            raise ConnectionAbortedError("Client disconnected")
        if self.ending.is_set():
            raise RequestError("Trial has ended", 409)
        state = self.status()
        if state["done"] and not (
            allow_final_frame and state["termination_reason"] == "steps" and self.clock() < self.deadline
        ):
            raise RequestError("Trial has ended", 409)
        if not self.reset_complete.is_set():
            raise RequestError("Simulator reset is in progress", 409)

    def _backend_failed(self):
        self.reason = "backend_error"
        return RequestError("Simulator operation failed", 503)

    def observe(self, payload, *, disconnected=None):
        with self.lock:
            self._active(disconnected)
            if not exact_dict(payload, (), ("camera",)):
                raise RequestError("Only a camera name may be supplied")
            camera = payload.get("camera")
            if isinstance(camera, str) and self.spec.get("camera_calibration"):
                telemetry, frames = self.observe_snapshot({"cameras": [camera]}, disconnected=disconnected)
                return telemetry, frames[camera]["data"]
            if camera is not None:
                if not isinstance(camera, str) or camera not in self.spec["cameras"]:
                    raise RequestError("Unknown camera")
                if self.images >= self.budget.max_fixed_images:
                    raise RequestError("Image budget exhausted", 429)
                self.images += 1
            try:
                observation = safe_observation(self.backend.observe(camera), self.spec, camera)
            except Exception:
                raise self._backend_failed() from None
            if camera is not None:
                self._event("camera_capture", cameras=[camera], depth=False)
            return observation

    def observe_snapshot(self, payload, *, disconnected=None):
        with self.lock:
            self._active(disconnected)
            if not exact_dict(payload, (), ("cameras", "depth", "seconds")):
                raise RequestError("Unexpected camera snapshot fields")
            seconds = payload.get("seconds", 0)
            if not number(seconds) or seconds != 0:
                raise RequestError("A snapshot requires seconds=0")
            names, mode = self._camera_request(payload)
            return self._snapshot(names, mode, disconnected)

    def inspect_camera(self, view, *, disconnected=None):
        with self.lock:
            self._active(disconnected, allow_final_frame=True)
            spec = self.spec.get("free_camera")
            if spec is None:
                raise RequestError("Free camera is unavailable")
            if not exact_dict(view, ORBIT_RANGES) or not all(
                    number(view[key]) and low <= view[key] <= high for key, (low, high) in ORBIT_RANGES.items()):
                raise RequestError("Free camera pose is outside the ranges in spec")
            if self.free_images >= self.budget.max_free_images:
                raise RequestError("Free camera image budget exhausted", 429)
            self.free_images += 1
            try:
                raw = self.backend.inspect_camera(view)
                frame = bridge_frame(raw, {**spec, "mount": {"type": "orbit"}}, False)
            except CameraUnavailable:
                self._event("camera_capture_failed", cameras=[FREE_CAMERA], orbit=view)
                self._active(disconnected, allow_final_frame=True)
                raise RequestError("Free camera could not capture that view", 422) from None
            except Exception:
                logging.getLogger(__name__).exception("Trusted free camera capture failed")
                raise self._backend_failed() from None
            self._active(disconnected, allow_final_frame=True)
            stamp = {"physics_steps": self.ticks, "orbit": view}
            if "physics_hz" in self.spec:
                stamp["sim_time_s"] = (self.ticks - self.episode_start_step) / self.spec["physics_hz"]
            self._event("camera_capture", cameras=[FREE_CAMERA], depth=False,
                        orbit=view, cam2world_gl=frame["cam2world_gl"])
            return stamp, {FREE_CAMERA: frame}

    def _camera_request(self, payload, *, sequence=False):
        mode = payload.get("depth", "none")
        modes = ("none", "last", "frames") if sequence else ("none", "last")
        if mode not in modes:
            raise RequestError(f"Depth must be one of {', '.join(modes)}")
        declared = self.spec.get("camera_calibration", {})
        names = payload.get("cameras", self.spec.get("default_cameras", []))
        if (not isinstance(names, list) or len(names) > MAX_CAMERAS
                or any(not isinstance(cam, str) or cam not in declared for cam in names)
                or len(set(names)) != len(names)):
            raise RequestError("Invalid or duplicate calibrated camera names")
        if mode != "none" and (not names or any(not declared[cam]["depth"] for cam in names)):
            raise RequestError("Depth not available for requested cameras")
        return names, mode

    def _snapshot(self, names, mode, disconnected=None):
        self._active(disconnected, allow_final_frame=True)
        declared = self.spec.get("camera_calibration", {})
        depth = mode == "last"
        cost = 1 + int(depth)
        if self.images + len(names) * cost > self.budget.max_fixed_images:
            raise RequestError("Image budget exhausted", 429)
        frames, observation = {}, None
        cam, phase = None, "observe"
        try:
            for cam in names:
                self._active(disconnected, allow_final_frame=True)
                phase = "worker_call"
                self.images += cost
                raw = self.backend.observe(cam, depth=mode)
                phase = "response_validation"
                if not isinstance(raw, dict) or not exact_dict(raw.get("camera"), (cam,)):
                    raise BackendError("Unexpected camera snapshot")
                sensor, _ = safe_observation({k: v for k, v in raw.items() if k != "camera"}, self.spec, None)
                if observation is not None and observation != sensor:
                    raise BackendError("Camera render changed the visible physics state")
                observation = sensor
                phase = "frame_validation"
                frames[cam] = bridge_frame(raw["camera"][cam], declared[cam], depth)
            if observation is None:
                observation, _ = safe_observation(self.backend.observe(None), self.spec, None)
        except (RequestError, ConnectionAbortedError):
            raise
        except CameraUnavailable:
            self._active(disconnected, allow_final_frame=True)
            raise RequestError("Simulator camera is temporarily unavailable", 503) from None
        except Exception:
            logging.getLogger(__name__).exception(
                "Trusted camera snapshot failed: camera=%s depth=%s phase=%s", cam, mode, phase)
            raise self._backend_failed() from None
        self._active(disconnected, allow_final_frame=True)
        stamp = {"physics_steps": self.ticks}
        if "physics_hz" in self.spec:
            stamp["sim_time_s"] = (self.ticks - self.episode_start_step) / self.spec["physics_hz"]
        if names:
            self._event("camera_capture", cameras=names, depth=depth)
        return {**observation, **stamp}, frames


    def _capture_plan(self, payload, ticks, *, with_status=False):
        watch = self.spec.get("watch")
        if watch is None:
            raise RequestError("Continuous observation is unavailable")
        names, mode = self._camera_request(payload, sequence=True)
        if not names:
            raise RequestError("A camera sequence requires at least one camera")
        rate = self.spec["physics_hz"]
        fps = payload.get("video_fps", watch["default_video_fps"])
        if type(fps) is not int or not 1 <= fps <= watch["max_video_fps"]:
            raise RequestError("Invalid video_fps")
        interior = (round(i * rate / fps) for i in range(1, math.ceil(ticks * fps / rate)))
        samples = [0, *(step for step in interior if step < ticks), ticks]
        if len(samples) > MAX_SEQUENCE_FRAMES:
            raise RequestError("Too many frames; use a shorter sequence or lower video_fps", 413)
        depth_frames = len(samples) if mode == "frames" else int(mode == "last")
        depth_count = len(names) * depth_frames
        max_bytes = len(samples) * (8 + MAX_HEADER + len(names) * MAX_PNG) + depth_count * DEPTH_BYTES
        if with_status:
            max_bytes += MAX_HEADER + 4
        if max_bytes > MAX_SEQUENCE:
            raise RequestError("Sequence exceeds byte limit; request fewer cameras or frames", 413)
        if self.images + len(samples) * len(names) + depth_count > self.budget.max_fixed_images:
            raise RequestError("Image budget exhausted", 429)
        return samples, names, mode

    def _capture_frame(self, names, mode, last, disconnected):
        depth = "last" if mode == "frames" or (mode == "last" and last) else "none"
        observation, frames = self._snapshot(names, depth, disconnected)
        blob = encode_snapshot(observation, frames)
        return struct.pack(">I", len(blob)) + blob

    def observe_sequence(self, payload, *, disconnected=None):
        with self.lock:
            self._active(disconnected)
            if not exact_dict(payload, ("seconds",), ("cameras", "depth", "video_fps")):
                raise RequestError("Unexpected camera sequence fields")
            seconds = payload["seconds"]
            if "watch" not in self.spec:
                raise RequestError("Continuous observation is unavailable")
            rate = self.spec["physics_hz"]
            if not number(seconds) or not 0 < seconds <= MAX_WATCH_S:
                raise RequestError("Invalid watch duration")
            ticks = round(seconds * rate)
            if ticks < 1 or not math.isclose(seconds * rate, ticks, rel_tol=0, abs_tol=1e-7):
                raise RequestError("Watch duration must be a whole number of physics steps")
            if self.ticks + ticks > self.budget.max_steps:
                raise RequestError("Control-step budget exceeded", 429)
            samples, names, mode = self._capture_plan(payload, ticks)
            start_step = self.ticks
            chunks = []
            for step in samples:
                while (remaining := start_step + step - self.ticks) > 0:
                    self.submit({"actions": [{"type": "wait", "steps": min(remaining, 120)}]},
                                disconnected=disconnected)
                chunks.append(self._capture_frame(names, mode, step == ticks, disconnected))
            return b"".join(chunks)

    def kinematics(self, request):
        with self.lock:
            self._active()
            arms = self.spec.get("kinematics", {}).get("joint_names")
            if arms is None:
                raise RequestError("Kinematics is unavailable", 404)
            if not isinstance(request, dict):
                raise RequestError("Invalid kinematics request")
            operation, side = request.get("op"), request.get("side")
            if not isinstance(side, str) or side not in arms:
                raise RequestError("Unknown kinematics arm")
            joints = arms[side]
            limits = self.spec["joint_limits_rad"]
            if operation == "fk":
                if (not exact_dict(request, ("op", "side", "q"))
                        or not joint_vector(request["q"], joints, limits)):
                    raise RequestError("FK requires q within the declared joint limits")
            elif operation == "ik":
                if (not exact_dict(request, ("op", "side", "pose"), ("seed",))
                        or not tcp_pose(request["pose"])
                        or ("seed" in request and not joint_vector(request["seed"], joints, limits))):
                    raise RequestError("IK requires a world TCP position and a unit wxyz quaternion")
            else:
                raise RequestError("Unknown kinematics operation")
            try:
                result = self.backend.kinematics(request)
                if operation == "fk":
                    if not exact_dict(result, ("pose",)) or not tcp_pose(result["pose"]):
                        raise BackendError("Invalid FK response")
                    result = {"ok": True, **result}
                elif (not isinstance(result, dict) or type(result.get("ok")) is not bool
                      or (result["ok"] and (not exact_dict(result, ("ok", "q"))
                                           or not joint_vector(result["q"], joints, limits)))
                      or (not result["ok"] and not exact_dict(result, ("ok",)))):
                    raise BackendError("Invalid IK response")
            except Exception:
                logging.getLogger(__name__).exception("Trusted robot kinematics failed")
                raise self._backend_failed() from None
            return {"op": operation, "side": side, **result}

    def _execute_segment(self, segment, remaining, disconnected):
        step_until = getattr(self.backend, "step_until", None)
        if step_until is None:
            ticks = self.backend.step(segment)
        else:
            ticks = step_until(segment, remaining, disconnected)
        if (type(ticks) is not int or not 0 <= ticks <= segment["steps"]
                or (ticks == 0 and self.clock() < self.deadline
                    and (disconnected is None or not disconnected()))):
            raise BackendError("Invalid executed ticks")
        self.ticks += ticks
        return ticks

    def submit(self, payload, *, disconnected=None):
        with self.lock:
            self._active(disconnected)
            try:
                if not exact_dict(payload, ("actions",), ("cameras", "video_fps", "depth")):
                    raise RequestError("Unexpected submit fields")
                actions = check_actions(payload["actions"], self.spec)
                duration = sum(action["steps"] for action in actions)
                if duration > self.budget.max_steps - self.ticks:
                    raise RequestError("Control-step budget exceeded", 429)
                record = len(payload) > 1
                if record:
                    samples, names, mode = self._capture_plan(payload, duration, with_status=True)
            except RequestError:
                self.rejected += 1
                raise

            frames = []
            start = self.ticks
            pending = iter(samples[1:]) if record else iter(())
            next_sample = next(pending, None)

            def capture(last):
                try:
                    frames.append(self._capture_frame(names, mode, last, disconnected))
                except RequestError as exc:
                    if exc.status != 409 or self.status()["termination_reason"] != "wall_clock":
                        raise

            if record:
                capture(False)

            def stopped():
                return (self.ending.is_set() or self.clock() >= self.deadline
                        or (disconnected is not None and disconnected()))

            executed = 0
            for action in actions:
                started_at = self.render_meter.clock()
                requested = action["steps"]
                applied = 0
                failed = False
                try:
                    while applied < requested:
                        if self.ending.is_set():
                            break
                        if disconnected is not None and disconnected():
                            raise ConnectionAbortedError("Client disconnected")
                        remaining = self.deadline - self.clock()
                        if remaining <= 0:
                            break
                        count = requested - applied
                        if next_sample is not None:
                            count = min(count, start + next_sample - self.ticks)
                        sample_trajectory = self.trajectory is not None and not self.trajectory.failed
                        if sample_trajectory:
                            count = 1
                        segment = {**action, "steps": count}
                        if applied:
                            segment.pop("tool_control", None)
                            segment.pop("gripper_effort_n", None)
                        if action.get("interpolate") == "linear":
                            segment["_ramp"] = [applied, requested]
                        try:
                            ticks = self._execute_segment(segment, remaining, stopped)
                        except Exception:
                            failed = True
                            raise self._backend_failed() from None
                        applied += ticks
                        if sample_trajectory and ticks:
                            self._sample_trajectory()
                        if next_sample is not None and self.ticks == start + next_sample:
                            capture(next_sample == duration)
                            next_sample = next(pending, None)
                        if ticks < count:
                            break
                finally:
                    if applied:
                        self.actions += 1
                        executed += 1
                    if applied or failed:
                        state = "backend_error" if failed else "executed"
                        self.journal.append({"action": action, "physics_ticks": applied or None, "state": state})
                        self._event("robot_action", started_monotonic_s=started_at,
                                    control_row=len(self.journal), action=action["type"],
                                    physics_ticks=applied, state=state)
                if applied < requested:
                    break
            result = {"executed_rows": executed, **self.status()}
            return encode_action_sequence(result, frames) if record else result

    def _accept_reset(self, payload, disconnected):
        with self.lock:
            self._active(disconnected)
            if not exact_dict(payload, ()):
                raise RequestError("Reset does not accept a seed or options")
            if self.resets >= self.budget.resets:
                raise RequestError("Reset budget exhausted", 429)
            self.reset_complete.clear()
            return self.status_snapshot()

    def reset(self, payload, *, disconnected=None):
        self._accept_reset(payload, disconnected)
        return self._replace_episode(disconnected)

    def request_reset(self, *, disconnected=None):
        accepted = self._accept_reset({}, disconnected)

        def replace():
            try:
                self._replace_episode(None)
            except RequestError:
                # The old episode stays available if warming the replacement fails.
                pass

        try:
            Thread(target=replace, daemon=True, name="simulator-reset").start()
        except BaseException:
            self.reset_complete.set()
            raise
        return accepted

    def _replace_episode(self, disconnected):
        def cancelled():
            return (self.ending.is_set() or self.reason is not None or self.clock() >= self.deadline
                    or (disconnected is not None and disconnected()))

        def check_commit():
            if disconnected is not None and disconnected():
                raise ConnectionAbortedError("Client disconnected")
            if self.ending.is_set() or self.reason is not None or self.clock() >= self.deadline:
                raise RequestError("Trial has ended", 409)

        disposable = None
        committed = False
        try:
            # Keep the current episode available to the verifier until the replacement is ready.
            disposable = (self.factory(self.seed) if self.reset_factory is None
                          else self.reset_factory(self.seed, cancelled, episode_id=self.resets + 1))
            if safe_spec(disposable.spec()) != self.spec:
                raise BackendError("Spec changed on reset")
            with self.lock:
                check_commit()
                self._sample_trajectory()
                check_commit()
                self.backend, disposable = disposable, self.backend
                committed = True
                self.episode_start_step = self.ticks
                self.resets += 1
                self.journal.append({"reset": self.resets})
                self._event("reset", control_row=len(self.journal))
                self._sample_trajectory()
        except (RequestError, ConnectionAbortedError):
            check_commit()
            raise
        except Exception:
            check_commit()
            logging.getLogger(__name__).exception("Replacement simulator failed to initialize")
            raise RequestError("Simulator reset failed", 503) from None
        finally:
            try:
                if disposable is not None:
                    if committed:
                        disposable.close()
                    else:
                        getattr(disposable, "abort", disposable.close)()
            except Exception:
                logging.getLogger(__name__).exception("Failed to close an unused simulator worker")
            finally:
                self.reset_complete.set()
        return self.status()

    def finalize(self):
        self.finish_agent_clock()
        with self.lock:
            if self.result is not None:
                return self.result
            self.status()
            if self.reason is None:
                self.reason = "finished"
            evaluation = None
            if self.reason != "backend_error":
                self._sample_trajectory()
                try:
                    evaluation = self.backend.evaluate()
                    if not isinstance(evaluation, dict) or type(evaluation.get("success")) is not bool:
                        raise BackendError("Missing verifier success flag")
                except Exception:
                    self.reason = "backend_error"
                    evaluation = None
            elapsed, credit, rendered = self._wall_usage()
            self.result = {
                "schema": "labatlas-trial/1", "task_id": self.spec["task_id"],
                "seed": self.seed, "termination_reason": self.reason,
                "evaluation": evaluation, "journal": self.journal, "budget": asdict(self.budget),
                "usage": {"physics_steps": self.ticks, "images": self.images + self.free_images,
                          "fixed_images": self.images, "free_images": self.free_images, "resets": self.resets,
                          "action_rows": self.actions, "rejected_submissions": self.rejected,
                          "elapsed_s": elapsed, "render_seconds": credit,
                          "measured_render_seconds": rendered,
                          "inference_timing": self.render_meter.inference_state(),
                          "charged_wall_seconds": elapsed - credit},
            }
            self._event("trial_ended", at=self.wall_end, reason=self.reason)
            if self.trajectory is not None:
                self.result["trajectory"] = self.trajectory.finish(backend_failed=self.reason == "backend_error")
            return self.result

    def close(self):
        self.ending.set()
        try:
            with self.lock:
                try:
                    self.backend.close()
                finally:
                    if self.trajectory is not None:
                        self.trajectory.close()
        finally:
            self.reset_complete.wait(timeout=15)
