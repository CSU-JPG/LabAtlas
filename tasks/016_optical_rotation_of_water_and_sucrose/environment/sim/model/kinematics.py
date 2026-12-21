"""Solve Cartesian paths using the composed Panda/LEAP joint and tip frames."""
from dataclasses import dataclass
from math import radians

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .robot_frames import ARMS, PALMS
PANDA = tuple(f"panda_joint{i}" for i in range(1,8))
LEAP = tuple(f"tn__{i}_" for i in range(16))
AXES = dict(zip("XYZ", np.eye(3)))


def matrix(point, rotation=None):
    value = np.eye(4)
    value[:3, 3] = point
    if rotation is not None:
        value[:3, :3] = rotation.as_matrix()
    return value


def transform(value):
    return np.asarray(value).T.copy()


def origin(cache, prim):
    return transform(cache.GetLocalToWorldTransform(prim))


def point_at(pose, point):
    return pose[:3, :3] @ point + pose[:3, 3]


def frame(x, z):
    x = np.asarray(x, dtype=float)
    x /= np.linalg.norm(x)
    z = np.asarray(z, dtype=float)
    z -= x * np.dot(x, z)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


@dataclass
class Joint:
    parent: str
    before: np.ndarray
    after: np.ndarray
    axis: np.ndarray | None
    slot: int | None
    path: str


class ArmModel:
    def __init__(self, stage, side):
        self.prefix = ARMS[side]
        self.base = self.prefix + "/panda_link0"
        self.palm = PALMS[side]
        self.wrist = self.prefix + "/panda_link7"
        self.cache = UsdGeom.XformCache()
        self.base_pose = origin(self.cache, stage.GetPrimAtPath(self.base))
        self.joints = {}
        self.by_slot = {}
        self.tree = {}
        self.lower = np.zeros(23)
        self.upper = np.zeros(23)
        self.stage = stage
        labels = PANDA + LEAP
        self.links = []
        self.tips = {}
        self.tip_points = {}
        for p in Usd.PrimRange(stage.GetPrimAtPath(self.prefix)):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                self.links.append(str(p.GetPath()))
                if p.GetName() in ("fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip"):
                    self.tips[p.GetName()] = str(p.GetPath())
                    self.tip_points[p.GetName()] = self.local_tip(p)
            if not p.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(p)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not a or not b or not str(a[0]).startswith(self.prefix):
                continue
            slot = None
            axis = None
            if p.IsA(UsdPhysics.RevoluteJoint):
                rev = UsdPhysics.RevoluteJoint(p)
                slot = labels.index(p.GetName())
                axis = AXES[rev.GetAxisAttr().Get()]
                self.lower[slot] = radians(rev.GetLowerLimitAttr().Get())
                self.upper[slot] = radians(rev.GetUpperLimitAttr().Get())

            def local(position, quaternion):
                return matrix(position, Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()]))

            spec = Joint(str(a[0]), local(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                         np.linalg.inv(local(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())),
                         axis, slot, str(p.GetPath()))
            self.joints[str(b[0])] = spec
            if slot is not None:
                self.by_slot[slot] = spec
        assert len(self.by_slot) == 23, self.by_slot.keys()
        for path in set(self.links).intersection(self.joints):
            self.path_to(path)

    def local_tip(self, prim):
        # Select the last portion of the real distal CAD, clear of its hinge.
        inverse = np.linalg.inv(origin(self.cache, prim))
        candidates = []
        for obj in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not obj.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(obj)
            v = np.asarray(mesh.GetPointsAttr().Get())
            xf = inverse @ origin(self.cache, obj)
            candidates.append(v @ xf[:3, :3].T + xf[:3, 3])
        assert candidates, prim.GetPath()
        vertices = np.concatenate(candidates)
        near = np.linalg.norm(vertices, axis=1) > np.quantile(np.linalg.norm(vertices, axis=1), .70)
        head = vertices[near]
        return (head.min(axis=0) + head.max(axis=0)) / 2

    def path_to(self, path):
        if path not in self.tree:
            cursor = path
            joints = []
            while cursor != self.base:
                spec = self.joints[cursor]
                joints.append(spec)
                cursor = spec.parent
            self.tree[path] = tuple(reversed(joints))
        return self.tree[path]

    def pose(self, q, path):
        pose = self.base_pose.copy()
        for joint in self.path_to(path):
            pose = pose @ joint.before
            if joint.slot is not None:
                pose = pose @ matrix((0,0,0), Rotation.from_rotvec(joint.axis * q[joint.slot]))
            pose = pose @ joint.after
        return pose

    def pad(self, q, name):
        return point_at(self.pose(q, self.tips[name]), self.tip_points[name])

    def aim(self, q, path, target, preferred=None):
        limits = (self.lower[:7] + .014, self.upper[:7] - .014)
        preferred = np.asarray(q[:7] if preferred is None else preferred)
        seed = np.clip(q[:7], *limits)
        rotation = target[:3, :3]

        def error(arm):
            actual = self.pose(np.r_[arm, q[7:]], path)
            return np.r_[
                (actual[:3, 3] - target[:3, 3]) * 36,
                Rotation.from_matrix(rotation.T @ actual[:3, :3]).as_rotvec(),
                (arm - preferred) * .015,
            ]

        result = least_squares(error, seed, bounds=limits, max_nfev=75, ftol=1e-8)
        return np.r_[result.x, q[7:]], np.linalg.norm(result.fun[:3]) / 36, np.linalg.norm(result.fun[3:6])

