"""UR5e/Shadow forward and inverse kinematics using the composed USD joint frames."""

from dataclasses import dataclass
import math

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .clearance import FoldClearance

AXIS = {"X": np.array([1., 0., 0.]), "Y": np.array([0., 1., 0.]), "Z": np.array([0., 0., 1.])}
ARM_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
ARM_PATH = "/World/DualArm/{side}Arm"


def transform(position, rotation):
    matrix = np.eye(4)
    matrix[:3, 3] = position
    matrix[:3, :3] = rotation.as_matrix() if isinstance(rotation, Rotation) else rotation
    return matrix


def transform_usd(matrix):
    return np.asarray(matrix).T.copy()


def apply(matrix, point):
    return matrix[:3, :3] @ point + matrix[:3, 3]


def frame(forward, across):
    z = np.array(forward, dtype=float)
    z /= np.linalg.norm(z)
    x = np.array(across, dtype=float)
    x -= z * (z @ x)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    parent_frame: np.ndarray
    child_inverse: np.ndarray
    axis: np.ndarray | None
    limits: tuple[float, float] | None


class Arm:
    def __init__(self, stage, side):
        self.prefix = ARM_PATH.format(side=side.capitalize())
        self.base_path = self.prefix + "/base_link"
        self.palm_path = self.prefix + "/Hand/robot0_palm"
        cache = UsdGeom.XformCache()
        self.base = transform_usd(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self.base_path)))
        self.joints = {}
        self.by_name = {}
        self.paths = {}
        self.chains = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.prefix)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not a or not b or not a[0].HasPrefix(stage.GetPrimAtPath(self.prefix).GetPath()):
                continue
            name = prim.GetName()
            rotating = UsdPhysics.RevoluteJoint(prim)
            limits = None
            axis = None
            if rotating:
                axis = AXIS[rotating.GetAxisAttr().Get()]
                limits = tuple(math.radians(rotating.GetPrim().GetAttribute("physics:" + field).Get())
                               for field in ("lowerLimit", "upperLimit"))

            def local(pos, quat):
                r = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
                return transform(pos, r)

            data = Joint(name, str(a[0]),
                         local(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                         np.linalg.inv(local(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
                         axis, limits)
            self.joints[str(b[0])] = data
            self.by_name[name] = data
            self.paths[name] = str(prim.GetPath())
        self.lower, self.upper = np.asarray([self.by_name[n].limits for n in ARM_JOINTS]).T
        self.palm_chain = self.chain(self.palm_path)
        self.digits = {n: self.prefix + f"/Hand/robot0_{n}distal" for n in ("ff", "mf", "rf", "lf", "th")}
        for name, path in self.digits.items():
            self.chain(path)
        self.clearance = FoldClearance(stage, self)

    def chain(self, link):
        if link not in self.chains:
            chain = []
            cursor = link
            while cursor != self.base_path:
                data = self.joints[cursor]
                cursor = data.parent
                chain.append(data)
            self.chains[link] = chain[::-1]
        return self.chains[link]

    def _follow(self, chain, initial, angles):
        result = initial
        for joint in chain:
            result = result @ joint.parent_frame
            if joint.axis is not None:
                angle = angles.get(joint.name, 0.0)
                if angle:
                    result = result @ transform((0, 0, 0), Rotation.from_rotvec(angle * joint.axis))
            result = result @ joint.child_inverse
        return result

    def forward(self, arm, hand, link=None):
        angles = dict(zip(ARM_JOINTS, arm)) | hand
        return self._follow(self.chain(link or self.palm_path), self.base, angles)

    def finger_from_palm(self, hand, finger):
        return self._follow(self.chain(self.digits[finger])[len(self.palm_chain):], np.eye(4), hand)

    def solve(self, target, hand, before, *, alternatives=False):
        # Preserve the nearest branch where possible. Fallback seeds span elbow and wrist branches.
        goal = Rotation.from_matrix(target[:3, :3])

        def residual(q):
            pose = self.forward(q, hand)
            return np.r_[pose[:3, 3] - target[:3, 3],
                         .15 * (Rotation.from_matrix(pose[:3, :3]).inv() * goal).as_rotvec()]

        before = np.asarray(before, dtype=float)
        seeds = [before]
        if alternatives:
            seeds += [[shoulder, lift, elbow, -lift-elbow, wrist, 0.0]
                      for shoulder in (-1.55, -.25, 1.55)
                      for lift, elbow in ((-1.1, 1.9), (1.1, -1.9), (-1.7, -1.3))
                      for wrist in (-1.7, 1.7)]
        for seed in seeds:
            result = least_squares(residual, np.clip(seed, self.lower + .001, self.upper - .001),
                                   bounds=(self.lower, self.upper), max_nfev=85,
                                   ftol=1e-7, xtol=1e-7, gtol=1e-7)
            if (np.linalg.norm(result.fun[:3]) < .001 and np.linalg.norm(result.fun[3:]) < .002
                    and not self.clearance.conflicts(result.x)):
                return result.x
        raise RuntimeError(f"No {self.prefix} IK solution for palm {target[:3, 3].round(4).tolist()}")

    def clip_hand(self, targets):
        return {name: float(np.clip(angle, *self.by_name[name].limits)) for name, angle in targets.items()}
