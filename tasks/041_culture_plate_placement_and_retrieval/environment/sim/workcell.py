"""Drive the frozen mobile robot and judge the carrier from trusted physics."""
import math
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from model.native import Runtime
from model.observer import Observer, rotation
from model.task_state import STEPS

GEOM = "/World/R1/Asset/Geometry/"
BASE = GEOM + "base_link"
TCP = np.array([.077,0.,0.])


class ArmChain:
    """The source arm's URDF joint transforms, composed with the live torso."""
    def __init__(self, robot, base, joints, urdf):
        self.robot, self.base = robot, base
        self.transforms = []
        self.limits = {}
        for name in joints:
            joint = urdf.find(f".//joint[@name='{name}']")
            offset, mount = self.position_rotation(joint.find("origin"))
            axis = np.fromstring(joint.find("axis").get("xyz"),sep=" ")
            bounds = joint.find("limit")
            self.limits[name] = [float(bounds.get(k)) for k in ("lower","upper")]
            self.transforms.append((offset,mount,axis))
        fixed = urdf.find(f".//joint[@name='{joints[0].split('_')[0]}_gripper_joint']")
        self.tip, _ = self.position_rotation(fixed.find("origin"))
        self.tip += TCP

    @staticmethod
    def position_rotation(origin):
        xyz = np.fromstring(origin.get("xyz","0 0 0"),sep=" ")
        rpy = np.fromstring(origin.get("rpy","0 0 0"),sep=" ")
        return xyz, Rotation.from_euler("xyz",rpy).as_matrix()

    def forward(self, q):
        p, quat = self.robot.pose(self.base)
        position = p.copy()
        basis = rotation(quat)
        for (offset,mount,axis), angle in zip(self.transforms,q,strict=True):
            position += basis @ offset
            basis = basis @ mount @ Rotation.from_rotvec(angle*axis).as_matrix()
        matrix = np.eye(4)
        matrix[:3,:3] = basis
        matrix[:3,3] = position + basis @ self.tip
        return matrix


class CarrierObserver:
    """Choose the carrying hand from the first observed pickup."""
    def __init__(self, runtime, layout):
        self.candidates = [Observer(runtime,layout,side) for side in ("left","right")]

    @property
    def state(self):
        return self.candidates[0].state

    @property
    def last(self):
        return self.candidates[0].last

    def update(self):
        for observer in self.candidates:
            observer.update()
            if observer.state.step:
                self.candidates = [observer]
                break


class Checks:
    def __init__(self, observer):
        self.observer = observer

    def result(self):
        state = self.observer.state
        last = self.observer.last or {}
        events = {event["step"]: event["t_s"] for event in state.events}
        checks = {}
        for key in STEPS:
            passed = key in events
            if passed:
                evidence = {"status": "passed", "sim_time_s": events[key]}
            else:
                evidence = {
                    "status": "failed", "sim_time_s": last.get("t", 0.),
                    "door_deg": last.get("door_deg"),
                    "carrier_xy_z_m": last.get("tray_xyz"),
                    "base_x_y_yaw": last.get("base_xyyaw"),
                    "contacts": sorted(last.get("contacts", ())),
                    "measured_interruption": state.violation,
                }
            checks[key] = {"passed": passed, "evidence": evidence}
        return {
            "scoring_policy": "independent_progress",
            "success": all(check["passed"] for check in checks.values()),
            "scoring_checks": checks,
        }


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        from isaacsim.core.experimental.prims import Articulation
        from pxr import UsdPhysics

        for key,value in setup["render_appearance"].items():
            carb.settings.get_settings().set(key,value)
        self.rt = Runtime(app,path,setup["physics_hz"])
        self.stage = self.rt.stage
        self.view = Articulation(BASE)
        self.names = list(self.view.dof_names)
        if self.names != list(setup["joints"]):
            raise RuntimeError("Unexpected mobile robot actuator order")
        self.home = self.view.get_dof_position_targets().numpy()[0].copy()
        self.wheel_limits = {}
        self.limits = {}
        for key in setup["wheels"]:
            i = self.names.index(key)
            self.home[i] = 0.
            self.limits[key] = [0.,0.]
            prim = self.stage.GetPrimAtPath(setup["joints"][key])
            maximum = prim.GetAttribute("physxJoint:maxJointVelocity").Get()
            self.wheel_limits[key] = (
                min(12., math.radians(maximum))
                if maximum is not None and math.isfinite(maximum) and maximum > 0
                else 12.
            )
        self.position_axes = []
        self.wheel_rates = {}
        urdf = ElementTree.parse(path.parent.parent/"kinematics/arms.urdf")
        self.kinematic_chains = {
            side: ArmChain(self.rt,GEOM+side+"_arm_base_link",arm["joints"],urdf)
            for side,arm in setup["arms"].items()
        }
        self.hands = {side:arm["tcp"] for side,arm in setup["arms"].items()}
        self.fingers = {side:[self.names.index(name) for name in pair]
                        for side,pair in setup["finger_joints"].items()}
        self.jaw_rest = {}
        for side,pair in setup["finger_joints"].items():
            positions = [UsdPhysics.PrismaticJoint.Get(self.stage,setup["joints"][name]).GetLocalPos0Attr().Get()[1]
                         for name in pair]
            self.jaw_rest[side] = abs(positions[0]-positions[1])
        self.observer = CarrierObserver(self.rt,setup["layout"])
        self.checks = Checks(self.observer)

    def advance(self, q, dq, tick):
        if self.position_axes:
            self.view.set_dof_position_targets(q[self.position_axes][None],dof_indices=self.position_axes)
        if self.wheel_rates:
            self.view.set_dof_velocity_targets([list(self.wheel_rates.values())],dof_indices=list(self.wheel_rates))
        self.rt.step()
        self.observer.update()

    def advance_wait(self, q, dq, tick):
        self.rt.step()
        self.observer.update()

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.view.get_dof_positions,self.view.get_dof_velocities,
                                                self.view.get_dof_efforts))

    def read_hands(self):
        q = self.view.get_dof_positions().numpy()[0]
        poses, openings = {}, {}
        for side,path in self.hands.items():
            p, orientation = self.rt.pose(path)
            poses[side] = {"position_m":(p + rotation(orientation) @ TCP).tolist(),
                           "quaternion_wxyz":orientation.tolist()}
            openings[side] = self.jaw_rest[side]+float(q[self.fingers[side]].sum())
        return poses,openings

    def odometry(self):
        p,q = self.rt.pose(BASE)
        r = rotation(q)
        return float(p[0]),float(p[1]),math.atan2(float(r[1,0]),float(r[0,0]))

    def update_usd(self):
        self.rt.live.update_transformations(False,True,False,False)

    def refresh_visuals(self):
        pass

    def close(self):
        self.rt.stop()
        self.rt.ctx.close_stage()
