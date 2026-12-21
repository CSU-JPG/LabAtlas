"""Native iiwa14 joint frames and WSG50 articulation commands."""

import math

import numpy as np

from scipy.spatial.transform import Rotation

ARM = "/World/IIWA"

BASE = ARM + "/Geometry/base"

GRIPPER = ARM + "/Gripper"

FINGERS = [GRIPPER + "/" + side + "_finger" for side in ("left", "right")]

TCP = GRIPPER + "/body/TCP"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))

FINGER_JOINTS = ("left_finger_sliding_joint", "right_finger_sliding_joint")

CLOSED_GAP = 0.005

OPEN_GAP = 0.096

GRASP = Rotation.from_euler("z", 90, degrees=True)

AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}

def _rot(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

def _dofs(stage):
    from pxr import Usd, UsdPhysics

    return {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(ARM))
            if p.IsA(UsdPhysics.Joint)}

def _jaw_travel(gap):
    if not CLOSED_GAP <= gap <= CLOSED_GAP + 0.110:
        raise ValueError(f"WSG50 gap out of range: {gap}")
    half = (gap - CLOSED_GAP) / 2
    return (-half, half)

class Kinematics:
    def __init__(self, stage):
        from pxr import UsdGeom, UsdPhysics

        cache = UsdGeom.XformCache()
        base = stage.GetPrimAtPath(BASE)
        world = cache.GetLocalToWorldTransform(base)
        self.position = np.array(world.ExtractTranslation())
        self.rotation = _rot(world.ExtractRotationQuat())
        self.frames = []
        self.link_paths = [BASE]
        self.bounds = []
        joints = _dofs(stage)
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
        tcp = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(TCP)) * wrist.GetInverse()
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

class Control:
    def __init__(self, stage, kinematics):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import UsdPhysics

        self.kinematics = kinematics
        self.view = Articulation(BASE)
        self.wrist = RigidPrim(kinematics.wrist)
        names = [str(path).split("/")[-1] for path in self.view.dof_paths[0]]
        self.arm = [names.index(n) for n in ARM_JOINTS]
        self.jaws = [names.index(n) for n in FINGER_JOINTS]
        if len(names) != 9:
            raise RuntimeError(f"iiwa14/WSG50 runtime DOFs {names}")
        joints = _dofs(stage)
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
        self.view.set_dof_max_efforts(self.effort_limits - np.abs(ff), dof_indices=self.arm)
        self.view.set_dof_efforts(ff, dof_indices=self.arm)
        self.view.set_dof_position_targets(self.target, dof_indices=self.arm)
        self.view.set_dof_position_targets(_jaw_travel(self.gap), dof_indices=self.jaws)
        return self.arm, ff, self.effort_limits - np.abs(ff)

    def current(self):
        coords = self.view.get_dof_positions().numpy()[0]
        return coords[self.arm].astype(float), float(np.ptp(coords[self.jaws]) + CLOSED_GAP)

    def pose(self):
        xyz, qw = self.wrist.get_world_poses()
        r = Rotation.from_quat(np.roll(qw.numpy()[0], -1))
        k = self.kinematics
        return xyz.numpy()[0].astype(float) + r.apply(k.tool_position), r * k.tool_rotation
