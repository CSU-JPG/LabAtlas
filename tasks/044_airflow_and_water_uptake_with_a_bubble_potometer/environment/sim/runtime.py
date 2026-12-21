"""Drive the frozen potometer workcell and score the two timed observations."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import NativeSession, launch


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from pxr import UsdPhysics
        from model.process_model import BubblePotometerProcess
        from model.ur5e_ik import UR5eRobotiqIK
        from model.verifier import IndependentPotometerVerifier

        context = omni.usd.get_context()
        World.clear_instance()
        if not context.open_stage(str(path)):
            raise RuntimeError("Cannot load the frozen potometer scene")
        for _ in range(10):
            app.update()
        self.stage = context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.dt = 1 / setup["physics_hz"]
        self.world = World(physics_dt=self.dt, rendering_dt=1/24, stage_units_in_meters=1.,
                           physics_prim_path="/World/PhysicsScene")
        self.world.reset()
        cfg = setup["configuration"]
        self.process = BubblePotometerProcess(self.stage, cfg)
        self.process.reset()
        for _ in range(48):
            self.world.step(render=False)
        self.process.capture_rest_references()
        self.process.reset()
        self.checks = Checks(IndependentPotometerVerifier(self.stage, cfg), self.process)
        self.names = list(setup["joints"])
        self.robot_root = setup["root"]
        self.ik = UR5eRobotiqIK(self.stage, self.robot_root)
        self.kinematic_chains = {"right": SimpleNamespace(forward=self.forward)}
        self.arm_joints = [self.stage.GetPrimAtPath(setup["joints"][n]) for n in self.names[:6]]
        self.arm_drives = [UsdPhysics.DriveAPI.Get(p, "angular") for p in self.arm_joints]
        finger = self.stage.GetPrimAtPath(setup["joints"][self.names[-1]])
        self.finger_drive = UsdPhysics.DriveAPI.Get(finger, "angular")
        self.configure_contacts()
        self.robot = SingleArticulation(prim_path=self.robot_root, name="ur5e_robot")
        self.robot.initialize()
        labels = list(self.robot.dof_names)
        self.indices = [labels.index(n) for n in self.names]
        self.tcp_path = setup["arms"]["right"]["tcp"]
        self.pads = setup["pads"]
        self.home = np.radians([cfg["robot"]["ready_joint_positions_deg"].get(n, 0.) for n in self.names])
        self.targets(self.home, np.zeros_like(self.home))
        for k, v in setup["render"].items():
            carb.settings.get_settings().set(k, v)

    def targets(self, q, dq):
        for drive, pos, speed in zip(self.arm_drives, np.degrees(q[:6]), np.degrees(dq[:6]), strict=True):
            drive.GetTargetPositionAttr().Set(float(pos))
            drive.GetTargetVelocityAttr().Set(float(speed))
        self.finger_drive.GetTargetPositionAttr().Set(float(np.degrees(q[-1])))

    def forward(self, q):
        point, rotation = self.ik.fk_tool(np.asarray(q))
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = rotation, point
        return result

    def read(self):
        return tuple(np.asarray(fn(), dtype=float).ravel()[self.indices] for fn in (
            self.robot.get_joint_positions, self.robot.get_joint_velocities, self.robot.get_measured_joint_efforts))

    def read_hands(self):
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        frame = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.tcp_path))
        q = frame.ExtractRotationQuat()
        pads = [cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(p)).ExtractTranslation() for p in self.pads]
        return {"right": {"position_m": list(frame.ExtractTranslation()),
                          "quaternion_wxyz": [q.GetReal(), *q.GetImaginary()]}}, {
            "right": float((pads[0] - pads[1]).GetLength())}

    def advance(self, q, dq, tick):
        self.targets(q, dq)
        self.world.step(render=False)
        self.process.step(self.dt)
        self.checks.observe()

    def update_usd(self):
        pass

    def refresh_visuals(self):
        self.process._apply_visuals()

    def close(self):
        from isaacsim.core.api import World

        self.world.stop()
        World.clear_instance()


    def configure_contacts(self):
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
        from model.ur5e_ik import JOINT_NAMES
        drive_tuning = {
            "shoulder_pan_joint": (8000.0, 260.0, 150.0),
            "shoulder_lift_joint": (9000.0, 300.0, 150.0),
            "elbow_joint": (8000.0, 240.0, 150.0),
            "wrist_1_joint": (3600.0, 90.0, 28.0),
            "wrist_2_joint": (3600.0, 90.0, 28.0),
            "wrist_3_joint": (1800.0, 45.0, 28.0),
        }
        for jname, drv in zip(JOINT_NAMES, self.arm_drives):
            st, dp, mf = drive_tuning[jname]
            drv.GetStiffnessAttr().Set(st)
            drv.GetDampingAttr().Set(dp)
            drv.GetMaxForceAttr().Set(mf)

        pad_mat_path = "/World/UR5eRobot/Gripper/Robotiq_2F_85/SiliconePadPhysicsMat"
        pad_mat = UsdShade.Material.Define(self.stage, pad_mat_path)
        pm = UsdPhysics.MaterialAPI.Apply(pad_mat.GetPrim())
        pm.CreateStaticFrictionAttr(0.95)
        pm.CreateDynamicFrictionAttr(0.80)
        pm.CreateRestitutionAttr(0.01)

        for p in Usd.PrimRange(self.stage.GetPrimAtPath(f"{self.robot_root}/Gripper/Robotiq_2F_85")):
            pstr = str(p.GetPath())
            if p.HasAPI(UsdPhysics.CollisionAPI) and ("inner_finger" in pstr or "finger_pad" in pstr):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    pad_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
                pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
                pc.CreateContactOffsetAttr().Set(0.0005)
                pc.CreateRestOffsetAttr().Set(0.0)
                pc.CreateTorsionalPatchRadiusAttr().Set(0.005)
                pc.CreateMinTorsionalPatchRadiusAttr().Set(0.002)

        if self.finger_drive:
            self.finger_drive.GetStiffnessAttr().Set(12.0)
            self.finger_drive.GetDampingAttr().Set(0.45)
            self.finger_drive.GetMaxForceAttr().Set(40.0)

        j_stop = self.stage.GetPrimAtPath("/World/TaskObjects/Potometer/Physics/StopcockJoint")
        if j_stop:
            drv_s = UsdPhysics.DriveAPI.Get(j_stop, "angular")
            if drv_s:
                drv_s.GetStiffnessAttr().Set(0.0)
                drv_s.GetDampingAttr().Set(0.015)


class Checks:
    def __init__(self, verifier, process):
        self.verifier, self.process = verifier, process

    def observe(self):
        self.verifier.update(self.process.query_state())

    def result(self):
        return self.verifier.result(self.process.query_state())


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, Workcell, warm_before_physics=True,
                  create_new_stage=False)
