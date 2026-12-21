"""Harbor adapter for the titration workcell's 46 physical drives."""

import base64
import io
import os
import traceback
from pathlib import Path

import numpy as np

from simbench.runtime import cameras
from simbench.runtime.camera_wire import SIZE
from simbench.runtime.control import target_samples, validated_action
from simbench.config.task_config import load_task_config
from simbench.runtime.trial_video import FPS, TrialVideo

from scoring import Checks

SIM = Path(__file__).resolve().parent
CAMERAS = {"first_person": "MainCamera", "observer": "StudentCamera",
           "left_arm": "LeftCamera", "right_arm": "RightCamera"}
PROFILES = {"normal": "Default left-finger stiffness and damping.",
            "firm": "Increased left-finger stiffness for a more rigid grasp.",
            "soft": "Reduced left-finger stiffness for compliant release."}


def create_session(seed):
    from isaacsim import SimulationApp

    config = load_task_config(SIM.parents[1])
    if seed != config.seed:
        raise ValueError("The frozen workcell uses one fixed seed")
    extra = ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
             "--/renderer/asyncInit=0"]
    portable = Path(os.environ.get("LABATLAS_KIT_PORTABLE_ROOT", "/tmp/labatlas-trial/kit-portable"))
    if portable.is_dir():
        extra += ["--portable-root", str(portable)]
    gpu = int(os.environ.get("LABATLAS_GPU", "0"))
    app = SimulationApp({
        "headless": True, "active_gpu": gpu, "physics_gpu": gpu, "multi_gpu": False,
        "limit_cpu_threads": 8, "width": 640, "height": 480,
        "renderer": "RealTimePathTracing", "extra_args": extra,
        "max_bounces": cameras.DEFAULT_RT2_BOUNCES,
        "max_specular_transmission_bounces": cameras.DEFAULT_RT2_BOUNCES,
    })
    try:
        from omni.kit.async_engine import run_coroutine
        from omni.timeline import get_timeline_interface
        import omni.replicator.core as rep
        from model.simulation import prepare_single_round

        rep.orchestrator.set_capture_on_play(False)
        future = run_coroutine(prepare_single_round())
        while not future.done():
            app.update()
        active = future.result()
        timeline = get_timeline_interface()
        timeline.pause()
        timeline.commit()
        return Session(app, config, active)
    except Exception:
        traceback.print_exc()
        app.close()
        raise


class Session:
    def __init__(self, app, config, active):
        from pxr import UsdGeom, UsdPhysics

        self.app, self.active = app, active
        self.stage = active["stage"]
        self.system = active["robot_view"]
        self.metadata = active["meta"]["robot"]
        self.hz = 240
        self.task_id = config.task_id
        self.checks = Checks(active, config.relative_error_tolerance, config.absolute_tolerance_in("mL"))
        by_path = {}
        self.arms = {}
        self.tips = {}
        self.adapters = {}
        self.left_hand = self.metadata["indices"]["left"]["fingers"]
        links = self.metadata["link_paths"]
        for side, arm in self.metadata["arms"].items():
            names = [f"{side}_panda_joint{i}" for i in range(1, 8)]
            self.arms[side] = names
            by_path.update((arm["joint_paths"][str(i)], name) for i, name in enumerate(names, 1))
            hand = arm["hand_joints"]
            by_path.update((path, f"{side}_{name.replace('.', '_')}") for name, path in hand.items())
            distal = ("joint_15.0", "joint_3.0") if "joint_15.0" in hand else ("thumb_joint_3", "index_joint_3")
            self.tips[side] = [links.index(str(UsdPhysics.RevoluteJoint.Get(
                self.stage, hand[name]).GetBody1Rel().GetTargets()[0])) for name in distal]
            self.adapters[side] = links.index(arm["hand"])
        self.names = [by_path[path] for path in self.metadata["dof_paths"]]
        self.indices = {name: i for i, name in enumerate(self.names)}
        if len(self.indices) != 46:
            raise ValueError("Expected 46 unique native drive names")
        lower, upper = (x.numpy()[0] for x in self.system.get_dof_limits())
        speed = self.system.get_dof_max_velocities().numpy()[0]
        self.joint_limits = dict(zip(self.names, np.stack((lower, upper), axis=1).tolist(), strict=True))
        self.velocity_limits = {n: float(s) for n, s in zip(self.names, speed, strict=True)
                                if np.isfinite(s) and s > 0}
        self.target = self.system.get_dof_position_targets().numpy()[0].copy()
        self.normal_gains = tuple(x.numpy()[0].copy() for x in self.system.get_dof_gains())
        self.profile = None
        self.solver = None

        self.use_recorded_camera_exposure = bool(active["meta"].get("recording_settings"))
        if self.use_recorded_camera_exposure:
            cameras.apply_recording_settings(active["meta"]["recording_settings"])
        source = active["meta"]["cameras"]
        self.cameras = {k: source["camera_paths"][v] for k, v in CAMERAS.items() if source["enabled"].get(v)}
        self.products = {}
        self.video = None
        width, height = SIZE
        for path in self.cameras.values():
            camera = UsdGeom.Camera.Get(self.stage, path)
            camera.CreateVerticalApertureAttr().Set(float(camera.GetHorizontalApertureAttr().Get()) * height / width)
        self.camera_specs = cameras.camera_specs(self.stage, self.cameras, {"left_arm", "right_arm"} & self.cameras.keys())
        self._prepare_first_rgb()
        self.video_stride = self.hz // FPS
        if os.environ.get("LABATLAS_RECORD_VIDEO") == "1":
            self.video = TrialVideo(Path(os.environ["LABATLAS_TRIAL_ARTIFACT_DIR"]),
                                    max_frames=2 + config.budget.max_steps // self.video_stride)
            self.record()

    def spec(self):
        return {
            "task_id": self.task_id,
            "description": "Perform one acid–base titration with two Panda arms and independently driven Allegro fingers.",
            "robot": {"tcp_frame": "mounted_hand", "tcp_reference_frame": "world"},
            "physics_hz": self.hz, "kinematics_joints": self.arms,
            "joint_limits_rad": self.joint_limits, "joint_velocity_limits_rad_s": self.velocity_limits,
            "linear_joint_targets": True, "drive_profiles": PROFILES,
            "cameras": list(self.cameras), "default_cameras": list(self.cameras),
            "camera_calibration": self.camera_specs,
        }

    def observe(self, camera=None, *, depth="none"):
        q = self.system.get_dof_positions().numpy()[0]
        dq = self.system.get_dof_velocities().numpy()[0]
        effort = self.system.get_dof_efforts().numpy()[0]
        transforms = self.system._physics_articulation_view.get_link_transforms()
        links = np.asarray(transforms.numpy() if hasattr(transforms, "numpy") else transforms)[0]
        poses = {side: {"position_m": links[index, :3].tolist(),
                        "quaternion_wxyz": links[index, [6, 3, 4, 5]].tolist()}
                 for side, index in self.adapters.items()}
        openings = {side: float(np.linalg.norm(links[i, :3] - links[j, :3]))
                    for side, (i, j) in self.tips.items()}
        data = {"tcp_pose": poses["right"], "tcp_poses": poses,
                "proprio": {"joint_pos": dict(zip(self.names, q.tolist())),
                            "joint_vel": dict(zip(self.names, dq.tolist())),
                            "joint_targets_rad": dict(zip(self.names, self.target.tolist())),
                            "joint_effort_readback_nm": dict(zip(self.names, effort.tolist())),
                            "gripper_openings_m": openings}}
        if camera is not None:
            data["camera"] = {camera: self.capture(camera, depth)}
        return data

    def kinematics(self, request):
        from scipy.spatial.transform import Rotation
        from model.ik import DualArmIK

        if self.solver is None:
            self.solver = DualArmIK(self.stage, self.metadata)
        side = request["side"]
        if request["op"] == "fk":
            point, rotation = self.solver.forward(side, request["q"])
            return {"pose": {"position_m": point.tolist(),
                             "quaternion_wxyz": Rotation.from_matrix(rotation).as_quat(scalar_first=True).tolist()}}
        pose = request["pose"]
        q = self.system.get_dof_positions().numpy()[0, self.metadata["indices"][side]["arm"]]
        solution, ok = self.solver.solve(side, pose["position_m"], pose["quaternion_wxyz"], request.get("seed", q))
        if not ok or not all(self.joint_limits[n][0] <= v <= self.joint_limits[n][1]
                             for n, v in zip(self.arms[side], solution)):
            return {"ok": False}
        return {"ok": True, "q": solution.tolist()}

    def refresh_visuals(self):
        """Liquid visuals are synchronized by the process at its physical cadence."""

    def _render(self, orchestrator, subframes):
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.timeline import get_timeline_interface

        cameras.render_without_physics(orchestrator, get_timeline_interface(),
                                       SimulationManager.get_simulation_time, subframes)

    def _prepare_first_rgb(self):
        from PIL import Image

        print("Preparing the first titration RGB frame", flush=True)
        for attempt in range(1, 4):
            try:
                frame = self.capture("first_person")
                with Image.open(io.BytesIO(base64.b64decode(frame["data_b64"]))) as image:
                    if all(lo == hi for lo, hi in image.getextrema()):
                        raise cameras.CameraUnavailable("The first titration frame has no scene detail")
            except cameras.CameraUnavailable as exc:
                if attempt == 3:
                    raise
                print(f"Titration RGB warmup attempt {attempt} failed: {exc}. Recreating the render product.",
                      flush=True)
                cameras.close_products(self.products)
            else:
                print("Titration RGB ready", flush=True)
                return

    def capture(self, camera, depth="none"):
        return cameras.capture(self, camera, depth, render_step=self._render, warmup_subframes=24)

    def record(self):
        self.video.capture_camera(self, "first_person", render_step=self._render)

    def set_profile(self, profile):
        if profile is None or profile == self.profile:
            return
        stiffness, damping = (values.copy() for values in self.normal_gains)
        if profile != "normal":
            stiffness[self.left_hand], damping[self.left_hand] = {"firm": (12., .2), "soft": (.96, .11000000685453415)}[profile]
        self.system.set_dof_gains(stiffnesses=stiffness[None], dampings=damping[None], update_default_gains=False)
        self.profile = profile

    def step(self, action):
        return self.step_until(action, None)

    def step_until(self, action, stopped):
        from model.simulation import step

        action = action.copy()
        profile = action.pop("drive_profile", None)
        _, arm, feed, _ = validated_action(action, self.joint_limits, self.velocity_limits, {})
        target, velocity = self.target.copy(), np.zeros_like(self.target)
        for name, value in arm.items():
            target[self.indices[name]] = value
        for name, value in feed.items():
            velocity[self.indices[name]] = value
        executed = 0
        for position in target_samples(self, target, action):
            if stopped is not None and stopped():
                break
            self.set_profile(profile)
            self.target = position
            self.system.set_dof_position_targets(position[None])
            self.system.set_dof_velocity_targets(velocity[None])
            step(self.active)
            self.checks.observe()
            executed += 1
            if self.video is not None and self.active["steps"] % self.video_stride == 0:
                self.record()
        return executed

    def _finish_video(self):
        if self.video is None:
            return {"status": "disabled"}
        intervals, remainder = divmod(self.active["steps"], self.video_stride)
        if remainder and self.video.result is None:
            self.record()
        return self.video.finish(expected_frames=1 + intervals + bool(remainder))

    def evaluate(self):
        return {**self.checks.result(), "video": self._finish_video()}

    def close(self):
        try:
            self._finish_video()
            if self.video is not None:
                self.video.close_camera()
            cameras.close_products(self.products)
        finally:
            self.active["process"].close_tip_monitor()
            self.app.close()
