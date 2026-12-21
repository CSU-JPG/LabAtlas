"""Shared native articulation adapter for frozen workcells."""

import base64
import io
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np

from ..runtime import cameras
from ..runtime.camera_wire import SIZE
from ..runtime.control import FINGER_SPEED_M_S, command_readback, target_samples, validated_action
from ..config.task_config import load_task_config
from ..runtime.timing import render_phase
from ..runtime.trial_video import FPS, TrialVideo

HZ = 240
DT = 1 / HZ


def open_app(*, native_physx=False, create_new_stage=True, render_settings=None):
    from isaacsim import SimulationApp

    args = ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false", "--/renderer/asyncInit=0"]
    portable = os.environ.get("LABATLAS_KIT_PORTABLE_ROOT")
    if portable:
        args.extend(("--portable-root", portable))
    if native_physx:
        args.append("--/exts/isaacsim.core.simulation_manager/default_engine=physx")
    gpu = int(os.environ.get("LABATLAS_GPU", "0"))
    options = {"headless": True, "active_gpu": gpu, "physics_gpu": gpu,
               "multi_gpu": False, "limit_cpu_threads": 6 if native_physx else 8,
               "disable_viewport_updates": native_physx, "create_new_stage": create_new_stage,
               "width": SIZE[0], "height": SIZE[1], "extra_args": args,
               "renderer": "RealTimePathTracing",
               "max_bounces": cameras.DEFAULT_RT2_BOUNCES,
               "max_specular_transmission_bounces": cameras.DEFAULT_RT2_BOUNCES}
    if render_settings:
        for option, path in (
            ("renderer", "/rtx/rendermode"),
            ("max_bounces", "/rtx/rtpt/maxBounces"),
            ("max_specular_transmission_bounces", "/rtx/rtpt/maxSpecularAndTransmissionBounces"),
        ):
            if path in render_settings:
                options[option] = render_settings[path]
    with render_phase():
        return SimulationApp(options)


def launch(sim, seed, build, *, warm_before_physics=False, session_type=None, create_new_stage=True,
           native_physx=False, prepare_warmup=None):
    config = load_task_config(sim.parents[1])
    if seed != config.seed:
        raise ValueError("This workcell uses one frozen initial state")
    setup = json.loads((sim / "scene/initial_scene.json").read_text())
    settings = cameras.recording_settings(setup)
    app = open_app(native_physx=warm_before_physics or native_physx,
                   create_new_stage=create_new_stage, render_settings=settings)
    try:
        import omni.replicator.core as rep

        rep.orchestrator.set_capture_on_play(False)
        stage_path = sim / "scene/initial_scene.usdc"
        cameras.apply_recording_settings(settings)
        if warm_before_physics:
            warm_frozen_camera(app, stage_path, setup, prepare_warmup)
        workcell = build(app, stage_path, setup)
        session = NativeSession if session_type is None else session_type
        return session(app, workcell, config, setup, frame_checked=warm_before_physics)
    except Exception:
        traceback.print_exc()
        app.close()
        raise


def checked_rgb(task_id, capture):
    from PIL import Image

    print(f"Preparing the first {task_id} RGB frame", flush=True)
    with Image.open(io.BytesIO(base64.b64decode(capture()["data_b64"]))) as image:
        if all(lo == hi for lo, hi in image.getextrema()):
            raise RuntimeError(f"First {task_id} RGB frame contains no scene detail")
    print(f"{task_id} RGB ready", flush=True)


def warm_frozen_camera(app, path, setup, prepare_stage=None):
    """Prime the shader from the frozen scene before constructing contact-sensitive physics."""
    from types import SimpleNamespace
    import omni.usd
    from pxr import UsdGeom

    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"Cannot open {path} for camera warmup")
    app.update()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    camera_path = setup["cameras"]["first_person"]
    cam = UsdGeom.Camera.Get(stage,camera_path)
    cam.CreateVerticalApertureAttr().Set(float(cam.GetHorizontalApertureAttr().Get()) * SIZE[1] / SIZE[0])
    preview = SimpleNamespace(stage=stage,cameras={"first_person":camera_path},products={},
                              refresh_visuals=lambda:None)
    try:
        if prepare_stage is not None:
            prepare_stage(stage)
        cameras.apply_recording_settings(cameras.recording_settings(setup))
        checked_rgb(setup["description"],lambda:cameras.capture(preview,"first_person",warmup_subframes=24))
    finally:
        cameras.close_products(preview.products)
        context.close_stage()


def open_world(app, path, *, hz=HZ, fabric=True, play=True):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdPhysics

    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"Cannot open the frozen stage {path}")
    stage = context.get_stage()
    if stage.GetCompositionErrors():
        raise RuntimeError(f"Invalid frozen USD composition: {stage.GetCompositionErrors()}")
    stage.SetEditTarget(stage.GetSessionLayer())
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(scenes) != 1 or scenes[0].GetAttribute("physxScene:timeStepsPerSecond").Get() != hz:
        raise ValueError(f"The frozen USD must contain one {hz} Hz physics scene")
    SimulationManager.switch_physics_engine("physx")
    SimulationManager.enable_fabric(fabric)
    world = World(physics_dt=1 / hz, rendering_dt=1 / hz, stage_units_in_meters=1,
                  physics_prim_path=str(scenes[0].GetPath()), set_defaults=False)
    world.reset()
    if play:
        world.play()
    return stage, world


class PandaWorkcell:
    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import Articulation

        self.stage, self.world = open_world(app, path)
        self.art = Articulation(setup["articulation"])
        paths = [str(p) for p in self.art.dof_paths[0]]
        by_path = {path: name for name, path in setup["joints"].items()}
        self.names = [by_path[path] for path in paths]
        initial = np.array([[setup["home"][name] for name in self.names]], dtype=np.float32)
        zero = np.zeros_like(initial)
        self.art.set_dof_positions(initial)
        self.art.set_dof_velocities(zero)
        self.art.set_dof_position_targets(initial)
        self.art.set_dof_velocity_targets(zero)
        self.home = initial[0].copy()

    def read(self):
        return tuple(getter().numpy()[0] for getter in (
            self.art.get_dof_positions, self.art.get_dof_velocities, self.art.get_dof_efforts))

    def drive(self, q, dq):
        self.art.set_dof_position_targets(q[None])
        self.art.set_dof_velocity_targets(dq[None])
        self.world.step(render=False)

    def refresh_visuals(self):
        pass

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def close(self):
        self.world.stop()
        self.world.clear_instance()


def pose(matrix):
    from scipy.spatial.transform import Rotation

    return {"position_m": matrix[:3, 3].tolist(), "quaternion_wxyz":
            Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True).tolist()}


class JointChain:
    """World-frame FK from physical joint frames and the fixed flange transform."""

    def __init__(self, stage, paths, tcp):
        from pxr import UsdGeom, UsdPhysics

        cache = UsdGeom.XformCache()
        self.frames = []
        previous = None
        for path in paths:
            joint = UsdPhysics.RevoluteJoint.Get(stage, path)
            base = joint.GetBody0Rel().GetTargets()[0]
            body = joint.GetBody1Rel().GetTargets()[0]
            if previous is None:
                self.base = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(base))).T.copy()
            elif base != previous:
                raise ValueError(f"Non-contiguous arm chain at {path}")
            previous = body
            ahead = self._joint_frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            behind = self._joint_frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
            self.frames.append((ahead, np.linalg.inv(behind), axis))
        self.tip = (np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(previous))
                              .GetInverse()).T @
                    np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(tcp))).T)

    @staticmethod
    def _joint_frame(position, quaternion):
        from scipy.spatial.transform import Rotation

        result = np.eye(4)
        result[:3, :3] = Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]).as_matrix()
        result[:3, 3] = position
        return result

    def forward(self, q):
        from scipy.spatial.transform import Rotation

        result = self.base
        turn = np.eye(4)
        for value, (ahead, behind, axis) in zip(q, self.frames, strict=True):
            turn[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            result = result @ ahead @ turn @ behind
        return result @ self.tip


class OrderedChecks:
    def __init__(self, criteria, hz=HZ):
        self.hz = hz
        self.criteria = tuple(criteria)
        self.completed = {}
        self.ticks = 0
        self.evidence = {}

    @property
    def current(self):
        index = len(self.completed)
        return self.criteria[index] if index < len(self.criteria) else None

    def update(self, valid, seconds, step, **measurements):
        self.ticks = self.ticks + 1 if valid else 0
        self.evidence = dict(sim_time_s=step / self.hz, stable_s=self.ticks / self.hz,
                             **measurements)
        if self.ticks >= max(1, math.ceil(seconds * self.hz)):
            self.completed[self.current] = dict(status="passed", **self.evidence)
            self.ticks = 0
            self.evidence = {}

    def result(self):
        return {"success": self.current is None, "scoring_checks": {
            key: {"passed": key in self.completed,
                  "evidence": self.completed[key] if key in self.completed
                  else dict(status="failed", **self.evidence) if key == self.current
                  else {"status": "blocked"}}
            for key in self.criteria}}


class NativeSession:
    hz = HZ

    def __init__(self, app, workcell, config, setup, *, frame_checked=False):
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdGeom, UsdPhysics

        self.app, self.workcell = app, workcell
        self.hz = setup.get("physics_hz", HZ)
        if type(self.hz) is not int or self.hz < FPS or self.hz % FPS:
            raise ValueError("Native physics rate must be an integer multiple of the recording rate")
        self.stage, self.task_id = workcell.stage, config.task_id
        self.description = setup["description"]
        self.names = workcell.names
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.target = workcell.home.copy()
        self.ticks = 0
        self.joint_limits, self.velocity_limits = {}, {}
        self.fingers = {side: [self.indices[name] for name in pair]
                        for side, pair in setup.get("finger_joints", {}).items()}
        self.gripper_limits, self.gripper_velocities = {}, {}
        for side, pair in setup.get("finger_joints", {}).items():
            joints = [UsdPhysics.PrismaticJoint.Get(self.stage, setup["joints"][n]) for n in pair]
            self.gripper_limits[side] = [max(j.GetLowerLimitAttr().Get() for j in joints),
                                         min(j.GetUpperLimitAttr().Get() for j in joints)]
            speed = FINGER_SPEED_M_S
            if setup.get("use_native_gripper_velocity_limits", False):
                limits = [j.GetPrim().GetAttribute("physxJoint:maxJointVelocity").Get() for j in joints]
                if any(v is None or not math.isfinite(v) or v <= 0 for v in limits):
                    raise ValueError(f"Missing native finger velocity limit for {side}")
                speed = min(limits)
            self.gripper_velocities[side] = speed
        self.drive_profiles = getattr(workcell, "drive_profiles", {})
        finger_names = {name for pair in setup.get("finger_joints", {}).values() for name in pair}
        self.rotation_indices = {name: i for name, i in self.indices.items() if name not in finger_names}
        self.has_velocity_targets = setup.get("velocity_targets", True)
        for name in self.rotation_indices:
            joint = UsdPhysics.RevoluteJoint.Get(self.stage, setup["joints"][name])
            # A command may preload a compliant finger against its original physical stop.
            upper = setup.get("target_upper_deg", {}).get(name, joint.GetUpperLimitAttr().Get())
            self.joint_limits[name] = [math.radians(joint.GetLowerLimitAttr().Get()), math.radians(upper)]
            speed = joint.GetPrim().GetAttribute("physxJoint:maxJointVelocity").Get()
            if self.has_velocity_targets and speed is not None and math.isfinite(speed) and speed > 0:
                self.velocity_limits[name] = math.radians(speed)
            elif self.has_velocity_targets and name in setup.get("target_velocity_limit_rad_s", {}):
                self.velocity_limits[name] = setup["target_velocity_limit_rad_s"][name]
        self.arms = setup["arms"]
        self.tcp_frame = setup["tcp_frame"]
        self.chains, self.readouts = {}, {}
        self.read_hands = getattr(workcell, "read_hands", None)
        for side, arm in self.arms.items():
            provided = getattr(workcell, "kinematic_chains", {}).get(side)
            self.chains[side] = provided if provided is not None else JointChain(
                self.stage, [setup["joints"][n] for n in arm["joints"]], arm["tcp"])
            if self.read_hands is None:
                self.readouts[side] = RigidPrim([arm["tcp"]] if side in self.fingers
                                              else [arm["tcp"], *arm["fingers"]])
        settings = cameras.recording_settings(setup)
        self.use_recorded_camera_exposure = bool(settings)
        cameras.apply_recording_settings(settings)
        self.cameras, self.products = setup["cameras"], {}
        self.publication_camera = setup.get("publication_camera")
        self.publication_rgb_lut = None
        if self.publication_camera is not None:
            publication = UsdGeom.Camera.Get(self.stage, self.publication_camera)
            if not publication:
                raise ValueError(f"Invalid publication camera: {self.publication_camera}")
            correction = publication.GetPrim().GetAttribute("labatlas:publicationRgbCurve")
            if correction and (curve := correction.Get()):
                inputs, outputs = np.asarray(curve).T
                self.publication_rgb_lut = np.rint(np.interp(np.arange(256), inputs, outputs)).astype(np.uint8)
        for path in self.cameras.values():
            camera = UsdGeom.Camera.Get(self.stage, path)
            camera.CreateVerticalApertureAttr().Set(float(camera.GetHorizontalApertureAttr().Get()) * SIZE[1] / SIZE[0])
        self.camera_specs = cameras.camera_specs(self.stage, self.cameras, set(self.cameras) & {"left_arm", "right_arm"})
        self.video = None
        self.video_stride = self.hz // FPS
        if not frame_checked:
            checked_rgb(self.task_id,lambda:self.capture("first_person"))
        if os.environ.get("LABATLAS_RECORD_VIDEO") == "1":
            self.video = TrialVideo(Path(os.environ["LABATLAS_TRIAL_ARTIFACT_DIR"]),
                                    max_frames=2 + config.budget.max_steps // self.video_stride)
            self.record()

    def spec(self):
        return {"task_id": self.task_id, "description": self.description,
                "robot": {"tcp_frame": self.tcp_frame, "tcp_reference_frame": "world"},
                "physics_hz": self.hz, "linear_joint_targets": True,
                "kinematics_joints": {side: arm["joints"] for side, arm in self.arms.items()},
                "joint_limits_rad": self.joint_limits, "joint_velocity_limits_rad_s": self.velocity_limits,
                "gripper_limits_m": self.gripper_limits,
                "gripper_velocity_limits_m_s": self.gripper_velocities,
                "gripper_effort_limits_n": getattr(self.workcell, "gripper_effort_limits_n", {}),
                "drive_profiles": self.drive_profiles,
                "tool_controls": getattr(self.workcell, "tool_controls", {}),
                "cameras": list(self.cameras), "default_cameras": list(self.cameras),
                "camera_calibration": self.camera_specs}

    def observe(self, camera=None, *, depth="none"):
        q, dq, effort = self.workcell.read()
        if self.read_hands is not None:
            poses, openings = self.read_hands()
        else:
            poses, openings = {}, {}
            for side, links in self.readouts.items():
                p, quat = (values.numpy() for values in links.get_world_poses())
                poses[side] = {"position_m": p[0].tolist(), "quaternion_wxyz": quat[0].tolist()}
                openings[side] = (float(q[self.fingers[side]].sum()) if side in self.fingers
                                  else float(np.linalg.norm(p[1] - p[2])))
        commands = command_readback(self.target, effort, self.rotation_indices, self.fingers)
        if not self.fingers:
            commands.pop("gripper_targets_m")
        reading = {"tcp_pose": poses["right"], "tcp_poses": poses,
                   "proprio": {"joint_pos": {n: float(q[i]) for n, i in self.rotation_indices.items()},
                               "joint_vel": {n: float(dq[i]) for n, i in self.rotation_indices.items()},
                               **commands,
                               "gripper_openings_m": openings}}
        if camera is not None:
            reading["camera"] = {camera: self.capture(camera, depth)}
        return reading

    def kinematics(self, request):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        side = request["side"]
        chain = self.chains[side]
        if request["op"] == "fk":
            return {"pose": pose(chain.forward(request["q"]))}
        target = request["pose"]
        rotation = Rotation.from_quat(target["quaternion_wxyz"], scalar_first=True)
        names = self.arms[side]["joints"]
        lower, upper = np.asarray([self.joint_limits[name] for name in names]).T
        initial = request.get("seed")
        if initial is None:
            initial = self.workcell.read()[0][[self.indices[name] for name in names]]

        def residual(q):
            actual = chain.forward(q)
            angle = (rotation.inv() * Rotation.from_matrix(actual[:3, :3])).as_rotvec()
            return np.r_[actual[:3, 3] - target["position_m"], 0.15 * angle]

        result = least_squares(residual, np.clip(initial, lower, upper), bounds=(lower, upper), max_nfev=100)
        if np.linalg.norm(result.fun[:3]) > .002 or np.linalg.norm(result.fun[3:]) > .0045:
            return {"ok": False}
        return {"ok": True, "q": result.x.tolist()}

    def refresh_visuals(self):
        self.workcell.update_usd()
        self.workcell.refresh_visuals()

    def _render(self, orchestrator, subframes):
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.timeline import get_timeline_interface

        timeline = get_timeline_interface()
        playing = timeline.is_playing()
        if playing:
            timeline.pause()
            timeline.commit()
        try:
            cameras.render_without_physics(orchestrator, timeline, SimulationManager.get_simulation_time, subframes)
        finally:
            if playing:
                timeline.play()
                timeline.commit()

    def capture(self, camera, depth="none"):
        return cameras.capture(self, camera, depth, render_step=self._render, warmup_subframes=24)

    def record(self):
        self.video.capture_camera(self, "first_person", render_step=self._render)

    def step(self, action):
        return self.step_until(action, None)

    def step_until(self, action, stopped):
        action = action.copy()
        profile = action.pop("drive_profile", None)
        tool = action.pop("tool_control", None)
        effort = action.pop("gripper_effort_n", {})
        _, position, velocity, grip = validated_action(
            action, self.joint_limits, self.velocity_limits, self.gripper_limits,
            gripper_velocities=self.gripper_velocities)
        q, dq = self.target.copy(), np.zeros_like(self.target)
        for name, value in position.items():
            q[self.indices[name]] = value
        for name, value in velocity.items():
            dq[self.indices[name]] = value
        for side, value in grip.items():
            q[self.fingers[side]] = value
        for side, value in action.get("gripper_velocity_m_s", {}).items():
            dq[self.fingers[side]] = value
        advance = (getattr(self.workcell, "advance_wait", self.workcell.advance)
                   if action["type"] == "wait" else self.workcell.advance)
        executed = 0
        for command in target_samples(self, q, action):
            if stopped is not None and stopped():
                break
            if profile is not None:
                self.workcell.set_profile(profile)
                profile = None
            if tool is not None:
                self.workcell.set_tool_control(tool)
                tool = None
            for side, value in effort.items():
                self.workcell.set_gripper_effort(side, value)
            effort = {}
            self.target = command
            self.ticks += 1
            advance(command, dq, self.ticks)
            executed += 1
            if self.video is not None and self.ticks % self.video_stride == 0:
                self.record()
        return executed

    def _finish_video(self):
        if self.video is None:
            return {"status": "disabled"}
        intervals, remainder = divmod(self.ticks, self.video_stride)
        if remainder and self.video.result is None:
            self.record()
        return self.video.finish(expected_frames=1 + intervals + bool(remainder))

    def evaluate(self):
        return {**self.workcell.checks.result(), "video": self._finish_video()}

    def close(self):
        try:
            self._finish_video()
            if self.video is not None:
                self.video.close_camera()
            cameras.close_products(self.products)
            self.workcell.close()
        finally:
            self.app.close()
