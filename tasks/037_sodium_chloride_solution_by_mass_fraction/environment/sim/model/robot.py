import math
import numpy as np
from scipy.spatial.transform import Rotation

ARM = "/World/IIWA"

SUPPORT_ARM = ARM + "/SupportArm"

SUPPORT_BASE = SUPPORT_ARM + "/Geometry/base"

SUPPORT_GRIPPER = SUPPORT_ARM + "/Gripper"

SUPPORT_FINGERS = [SUPPORT_GRIPPER + "/" + side + "_finger" for side in ("left", "right")]

BASE = ARM + "/Geometry/base"

GRIPPER = ARM + "/Gripper"

FINGERS = [GRIPPER + "/" + side + "_finger" for side in ("left", "right")]

TCP = GRIPPER + "/body/TCP"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))

FINGER_JOINTS = ("left_finger_sliding_joint", "right_finger_sliding_joint")

CLOSED_GAP = 0.005

OPEN_GAP = 0.096

AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}

def _rot(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

def _dofs(stage, arm=ARM):
    from pxr import Usd, UsdPhysics

    return {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(arm))
            if p.IsA(UsdPhysics.Joint) and
            not (arm == ARM and str(p.GetPath()).startswith(SUPPORT_ARM + "/"))}

def _jaw_travel(gap):
    if not CLOSED_GAP <= gap <= CLOSED_GAP + 0.110:
        raise ValueError(f"WSG50 gap out of range: {gap}")
    half = (gap - CLOSED_GAP) / 2
    return (-half, half)

class Kinematics:
    def __init__(self, stage, arm=ARM):
        from pxr import UsdGeom, UsdPhysics

        self.arm_path = arm
        self.base_path = arm + "/Geometry/base"
        self.gripper_path = arm + "/Gripper"
        self.fingers = tuple(self.gripper_path + "/" + side + "_finger" for side in ("left", "right"))
        cache = UsdGeom.XformCache()
        base = stage.GetPrimAtPath(self.base_path)
        world = cache.GetLocalToWorldTransform(base)
        self.position = np.array(world.ExtractTranslation())
        self.rotation = _rot(world.ExtractRotationQuat())
        self.frames = []
        self.link_paths = [self.base_path]
        self.bounds = []
        joints = _dofs(stage, arm)
        parent = base.GetPath()
        for name in ARM_JOINTS:
            joint = UsdPhysics.RevoluteJoint(joints[name])
            if joint.GetBody0Rel().GetTargets() != [parent]:
                raise RuntimeError(f"Unexpected parent at {name}")
            parent, = joint.GetBody1Rel().GetTargets()
            self.link_paths.append(str(parent))
            self.frames.append((
                np.array(joint.GetLocalPos0Attr().Get()), _rot(joint.GetLocalRot0Attr().Get()),
                np.array(joint.GetLocalPos1Attr().Get()), _rot(joint.GetLocalRot1Attr().Get()).inv(),
                np.array(AXES[str(joint.GetAxisAttr().Get())]),
            ))
            limit = np.deg2rad([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
            self.bounds.append(limit)
        self.wrist = str(parent)
        wrist = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
        tcp = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self.gripper_path + "/body/TCP")) * wrist.GetInverse()
        self.tool_position = np.array(tcp.ExtractTranslation())
        self.tool_rotation = _rot(tcp.ExtractRotationQuat())
        # PhysX revolute Drive targets are limited to ±2π even when a
        # source joint describes continuous position without a USD limit.
        lower, upper = np.asarray(self.bounds).T
        self.lower = np.maximum(lower, -2*math.pi+.045)
        self.upper = np.minimum(upper, 2*math.pi-.045)

    def forward(self, coordinates, jacobian=False):
        pos, rot = self.position.copy(), self.rotation
        axes, pivots = [], []
        for angle, (p0, r0, p1, r1, axis) in zip(coordinates, self.frames):
            pos += rot.apply(p0)
            rot = rot * r0
            if jacobian:
                axes.append(rot.apply(axis))
                pivots.append(pos.copy())
            rot = rot * Rotation.from_rotvec(axis * angle) * r1
            pos -= rot.apply(p1)
        tcp = pos + rot.apply(self.tool_position)
        result = (tcp, rot * self.tool_rotation)
        if jacobian:
            return (*result, np.cross(axes, tcp - pivots).T, np.asarray(axes).T)
        return result

    def link_poses(self, coordinates):
        """Read joint-frame FK using the same link coordinates as PhysX."""
        pos,rot=self.position.copy(),self.rotation
        result=[(pos.copy(),rot)]
        for angle,(p0,r0,p1,r1,axis) in zip(coordinates,self.frames):
            pos+=rot.apply(p0)
            rot=rot*r0*Rotation.from_rotvec(axis*angle)*r1
            pos-=rot.apply(p1)
            result.append((pos.copy(),rot))
        return result




class Control:
    def __init__(self, stage, kinematics, view=None):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import UsdPhysics

        self.kinematics = kinematics
        self.view = Articulation(BASE) if view is None else view
        self.wrist = RigidPrim(kinematics.wrist)
        paths = list(map(str, self.view.dof_paths[0]))
        joints = _dofs(stage, kinematics.arm_path)
        mapping = {name: [i for i, path in enumerate(paths) if path == str(joint.GetPath())]
                   for name, joint in joints.items() if name in ARM_JOINTS + FINGER_JOINTS}
        if any(len(mapping.get(name, [])) != 1 for name in ARM_JOINTS + FINGER_JOINTS):
            raise RuntimeError(f"Unmapped {kinematics.arm_path} joint paths: {mapping}; runtime {paths}")
        self.arm = [mapping[name][0] for name in ARM_JOINTS]
        self.jaws = [mapping[name][0] for name in FINGER_JOINTS]
        if len(paths) not in (9, 18) or len(self.view) != 1:
            raise RuntimeError(f"Expected one 9/18-DOF iiwa articulation, got {paths}")
        self.effort_limits = np.array([
            UsdPhysics.DriveAPI(joints[name], UsdPhysics.Tokens.angular).GetMaxForceAttr().Get()
            for name in ARM_JOINTS
        ])
        self.target = None
        self.gap = OPEN_GAP

    def initialize(self, home):
        self.view.set_dof_positions([*home, *_jaw_travel(OPEN_GAP)], dof_indices=self.arm + self.jaws)
        self.view.set_dof_velocities(0)
        self.target = np.asarray(home)

    def command(self):
        forces = self.view.get_dof_gravity_compensation_forces().numpy()[0, -self.view.num_dofs:]
        ff = np.clip(forces[self.arm], -self.effort_limits, self.effort_limits)
        limits = self.effort_limits - np.abs(ff)
        self.view.set_dof_max_efforts(limits, dof_indices=self.arm)
        self.view.set_dof_efforts(ff, dof_indices=self.arm)
        self.view.set_dof_position_targets(self.target, dof_indices=self.arm)
        self.view.set_dof_position_targets(_jaw_travel(self.gap), dof_indices=self.jaws)
        return ff, limits

    def current(self):
        coords = self.view.get_dof_positions().numpy()[0]
        return coords[self.arm].astype(float), float(np.ptp(coords[self.jaws]) + CLOSED_GAP)

    def pose(self):
        xyz, qw = self.wrist.get_world_poses()
        r = Rotation.from_quat(np.roll(qw.numpy()[0], -1))
        k = self.kinematics
        return xyz.numpy()[0].astype(float) + r.apply(k.tool_position), r * k.tool_rotation

