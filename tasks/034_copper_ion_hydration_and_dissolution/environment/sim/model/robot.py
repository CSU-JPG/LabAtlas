import math
import numpy as np
from scipy.spatial.transform import Rotation

ARM = "/World/SO101"

BASE = ARM + "/Geometry/base"

SHOULDER = BASE + "/shoulder"

WRIST = SHOULDER + "/upper_arm/lower_arm/wrist"

HAND = WRIST + "/gripper"

MOVING = HAND + "/moving_jaw_so101_v1"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

FIXED_PAD = np.array([-.0081, 0., -.101])

MOVING_PAD = np.array([-.012, -.078, .0192])

AXES = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}

def rotation(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

def joints(stage):
    from pxr import Usd, UsdPhysics

    return {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(ARM)) if p.IsA(UsdPhysics.Joint)}


class Kinematics:
    def __init__(self, stage):
        from pxr import UsdGeom, UsdPhysics

        base = stage.GetPrimAtPath(BASE)
        frame = UsdGeom.XformCache().GetLocalToWorldTransform(base)
        self.base = np.array(frame.ExtractTranslation())
        self.rotation = rotation(frame.ExtractRotationQuat())
        authored = joints(stage)
        parent = base.GetPath()
        self.frames, limits = [], []
        for name in JOINTS:
            j = UsdPhysics.RevoluteJoint(authored[name])
            if j.GetBody0Rel().GetTargets() != [parent]:
                raise RuntimeError(f"Unexpected SO-101 parent for {name}")
            parent, = j.GetBody1Rel().GetTargets()
            self.frames.append((
                np.array(j.GetLocalPos0Attr().Get()), rotation(j.GetLocalRot0Attr().Get()),
                np.array(j.GetLocalPos1Attr().Get()), rotation(j.GetLocalRot1Attr().Get()).inv(),
                np.array(AXES[str(j.GetAxisAttr().Get())]),
            ))
            limits.append(np.deg2rad([j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()]))
        self.lower, self.upper = np.array(limits).T
        self.pan_sign = float(self.frames[0][1].apply(self.frames[0][-1])[2])

    @staticmethod
    def joint(p, r, frame, angle):
        p0, r0, p1, r1, axis = frame
        new_r = r * r0 * Rotation.from_rotvec(axis * angle) * r1
        return p + r.apply(p0) - new_r.apply(p1), new_r

    def forward(self, q):
        p, r = self.base, self.rotation
        for frame, angle in zip(self.frames, q):
            p, r = self.joint(p, r, frame, angle)
        return p, r

    def gap(self, q):
        p, r = self.joint(np.zeros(3), Rotation.identity(), self.frames[-1], q)
        return float(p[0] + r.apply(MOVING_PAD)[0] - FIXED_PAD[0] - .0015)


class Control:
    def __init__(self, stage, kin, cfg):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import UsdPhysics

        self.kin = kin
        self.view = Articulation(BASE)
        self.hand = RigidPrim(HAND)
        names = [str(p).split("/")[-1] for p in self.view.dof_paths[0]]
        if set(names) != set(JOINTS):
            raise RuntimeError(f"Unexpected SO-101 DOFs: {names}")
        self.indices = [names.index(n) for n in JOINTS]
        self.arm = self.indices[:5]
        self.jaw = self.indices[-1:]
        authored = joints(stage)
        self.limits = np.array([UsdPhysics.DriveAPI(authored[name], "angular").GetMaxForceAttr().Get()
                                for name in JOINTS[:5]])
        self.cfg = cfg
        self.grip = math.radians(cfg["open_deg"])
        self.target = None
        self.last_velocity = np.zeros(5)

    def initialize(self, home):
        self.view.set_dof_positions([*home, self.grip], dof_indices=self.indices)
        self.view.set_dof_velocities(0)
        self.target = np.asarray(home)

    def command(self):
        g = self.view.get_dof_gravity_compensation_forces().numpy()[0, -self.view.num_dofs:]
        ff = np.clip(g[self.arm], -self.limits, self.limits)
        self.view.set_dof_max_efforts(self.limits - np.abs(ff), dof_indices=self.arm)
        self.view.set_dof_efforts(ff, dof_indices=self.arm)
        self.view.set_dof_position_targets(self.target, dof_indices=self.arm)
        self.view.set_dof_position_targets([self.grip], dof_indices=self.jaw)
        return self.arm, ff, self.limits - np.abs(ff)

    def current(self):
        return self.view.get_dof_positions().numpy()[0, self.indices].astype(float)

    def pose(self):
        xyz, q = self.hand.get_world_poses()
        return xyz.numpy()[0].astype(float), Rotation.from_quat(np.roll(q.numpy()[0], -1))

