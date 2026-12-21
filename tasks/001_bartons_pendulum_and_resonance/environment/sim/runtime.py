"""Preserve the native Barton cable, bob and Marvin/Wave control mechanics."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import launch, open_world
from simbench.config.task_config import load_task_config

SIM = Path(__file__).resolve().parent


# Camera ISO values measured in the lab034_shared_cool_task expert recording.
CAMERA_ISO = {
    "first_person": 35.35533905029297,
    "observer": 20.306310653686523,
    "left_arm": 107.1773452758789,
    "right_arm": 45.062522888183594,
}


def configure_capture(stage, cameras):
    """Apply the expert exposure to the cameras used by both RGB and video."""
    import carb
    from pxr import UsdGeom

    reference = UsdGeom.Camera.Get(stage, "/World/MigrationReview/Overview")
    compensation = reference.GetExposureAttr().Get()
    for name, iso in CAMERA_ISO.items():
        camera = UsdGeom.Camera.Get(stage, cameras[name])
        camera.GetExposureAttr().Set(compensation)
        camera.GetExposureIsoAttr().Set(iso)

    settings = carb.settings.get_settings()
    settings.set_int("/rtx/post/tonemap/op", 4)  # ACES
    settings.set_bool("/rtx/post/histogram/enabled", False)
    settings.set_float("/rtx/post/tonemap/filmIso", 52.0)


class Workcell:
    def __init__(self, app, path, setup):
        import omni.usd
        from scoring import Checks
        from model.apparatus import Pendulums
        from model.control import MarvinControl
        from model.markers import MarkerCheck

        self.hz = setup["physics_hz"]
        self.stage, self.world = open_world(app,path,hz=self.hz,fabric=False,play=False)
        configure_capture(self.stage, setup["cameras"])
        self.world.step(render=False)
        cfg = setup["source_config"]
        self.stage_id = omni.usd.get_context().get_stage_id()
        self.views = self.sim_views()
        self.pendulums = Pendulums(self.views, SIM/"model")
        self.robot = MarvinControl(self.stage,self.views,cfg)
        self.names = self.robot.names
        self.home = self.robot.command[0].copy()
        self.kinematic_chains = {side:SimpleNamespace(forward=arm.forward) for side,arm in self.robot.arms.items()}
        markers = MarkerCheck(self.robot,self.pendulums,cfg)
        tolerance = load_task_config(SIM.parents[1]).absolute_tolerance_in("deg")
        self.checks = Checks(self.robot, self.pendulums, markers, cfg, self.hz, tolerance)

    def sim_views(self):
        import omni.physics.tensors

        return omni.physics.tensors.create_simulation_view("numpy",stage_id=self.stage_id)

    def refresh_views(self):
        if self.views.is_valid:
            return
        from model.apparatus import PATH
        from model.kinematics import ROBOT

        view = self.views = self.sim_views()
        self.robot.view = view.create_articulation_view(ROBOT+"/root_joint")
        for side, arm in self.robot.arms.items():
            self.robot.flange_views[side] = view.create_rigid_body_view(arm.flange)
            self.robot.pad_views[side] = {key:view.create_rigid_body_view(path) for key,path in arm.pad.items()}
        for name in self.robot.marker_views:
            self.robot.marker_views[name] = view.create_rigid_body_view(PATH+"/"+name)
        self.pendulums.bodies = [view.create_rigid_body_view(PATH+"/"+name) for name in self.pendulums.names]
        self.pendulums.cables = [view.create_rigid_body_view(f"{PATH}/Cable{i:02d}")
                                 for i in range(len(self.pendulums.names))]

    def advance(self, q, dq, tick):
        self.refresh_views()
        self.robot.command[0] = q
        self.robot.drive()
        self.advance_wait(q,dq,tick)

    def advance_wait(self, q, dq, tick):
        self.refresh_views()
        self.checks.contact.contacts.clear()
        self.world.step(render=False)
        self.checks.observe(tick)

    def read(self):
        self.refresh_views()
        r = self.robot.view
        return r.get_dof_positions()[0],r.get_dof_velocities()[0],r.get_dof_projected_joint_forces()[0]

    def read_hands(self):
        self.refresh_views()
        poses, openings = {}, {}
        for side in ("left","right"):
            frame = self.robot.flange(side)
            pads = self.robot.pads(side)
            poses[side] = {"position_m":frame[:3].tolist(),
                           "quaternion_wxyz":np.roll(frame[3:],1).tolist()}
            openings[side] = float(np.linalg.norm(pads[0]-pads[1]))
        return poses, openings

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        pass

    def close(self):
        self.checks.contact.callback = None
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM, seed, Workcell, warm_before_physics=True)

