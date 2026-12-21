"""Forward kinematics from authoritative USD joint frames and bounded arm IK."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, UsdPhysics

from .robot import HANDS,PALMS,ROBOT


def matrix(transform):
    return np.asarray(transform,dtype=float).T.copy()


def pose(position, rotation):
    result = np.eye(4)
    result[:3,:3] = rotation
    result[:3,3] = position
    return result


def quat_matrix(quat):
    return Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]).as_matrix()


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    a0: np.ndarray
    a1i: np.ndarray
    axis: np.ndarray | None
    lower: float
    upper: float

    def move(self, angle):
        if self.axis is None:
            return self.a0 @ self.a1i
        return self.a0 @ pose([0,0,0],Rotation.from_rotvec(angle*self.axis).as_matrix()) @ self.a1i


class RobotModel:
    def __init__(self,stage):
        self.stage = stage
        cache = UsdGeom.XformCache()
        self.rest = lambda path: matrix(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
        self.model = {}
        self.joints = {}
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith(ROBOT+"/"):
                continue
            if not (prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.FixedJoint)):
                continue
            generic = UsdPhysics.Joint(prim)
            body0,body1 = generic.GetBody0Rel().GetTargets(),generic.GetBody1Rel().GetTargets()
            if not body0 or not body1 or not generic.GetJointEnabledAttr().Get():
                continue
            parent,child = str(body0[0]),str(body1[0])
            a0 = pose(generic.GetLocalPos0Attr().Get(),quat_matrix(generic.GetLocalRot0Attr().Get()))
            a1 = pose(generic.GetLocalPos1Attr().Get(),quat_matrix(generic.GetLocalRot1Attr().Get()))
            axis = None
            lo = hi = 0.
            name = prim.GetName()
            if prim.IsA(UsdPhysics.RevoluteJoint):
                rev = UsdPhysics.RevoluteJoint(prim)
                axis = np.eye(3)["XYZ".index(rev.GetAxisAttr().Get())]
                lo,hi = np.deg2rad([rev.GetLowerLimitAttr().Get(),rev.GetUpperLimitAttr().Get()])
            self.model[child] = Joint(name,parent,child,a0,np.linalg.inv(a1),axis,lo,hi)
            if axis is not None:
                self.joints[name] = self.model[child]

    def flange(self,side):
        return PALMS[side]

    def chain(self,child,parent=None):
        items = []
        while child != parent and child in self.model:
            j = self.model[child]
            items.append(j)
            child = j.parent
        if parent and child != parent:
            raise ValueError(f"No chain from {parent} to {child}")
        return child,list(reversed(items))

    def fk(self,child,angles,parent=None):
        base,items = self.chain(child,parent)
        transform = np.eye(4) if parent else self.rest(base)
        for j in items:
            transform = transform @ j.move(angles.get(j.name,0.))
        return transform

    def digit(self,side,finger,angles):
        path = HANDS[side]+f"/{side[0]}_{finger}_tip_sensor_frame"
        return self.fk(path,angles,self.flange(side))

    def arm(self,side):
        return [self.joints[f"{side}_joint{i}"] for i in range(1,8)]

    def solve(self,side,target,seed,wrist_target=None):
        joints = self.arm(side)
        names = [j.name for j in joints]
        lower = np.array([j.lower for j in joints])+.018
        upper = np.array([j.upper for j in joints])-.018
        flange = self.flange(side)
        base,chain = self.chain(flange)
        transforms = [self.rest(base)]
        def arm_fk(q):
            a = dict(zip(names,q))
            tf = transforms[0]
            for j in chain:
                tf = tf @ j.move(a.get(j.name,0.))
            return tf
        def residual(q):
            tf = arm_fk(q)
            dr = Rotation.from_matrix(target[:3,:3] @ tf[:3,:3].T).as_rotvec()
            error=np.r_[8*(tf[:3,3]-target[:3,3]),.72*dr,.017*(q-seed)]
            return error if wrist_target is None else np.r_[error,.14*(q[-1]-wrist_target)]
        answer=least_squares(residual,np.clip(seed,lower,upper),bounds=(lower,upper),max_nfev=100)
        tf = arm_fk(answer.x)
        error = float(np.linalg.norm(tf[:3,3]-target[:3,3]))
        angular = float(Rotation.from_matrix(target[:3,:3] @ tf[:3,:3].T).magnitude())
        return answer.x,error,angular

