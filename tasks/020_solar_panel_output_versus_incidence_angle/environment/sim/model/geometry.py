from dataclasses import dataclass
from itertools import product

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .trainer import ARM, HAND, INDEX_PATH

UR = ("shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint",
      "wrist_2_joint","wrist_3_joint")

FINGERS = {"WRJ1":0, "WRJ0":0, "FFJ3":0, "FFJ2":0, "FFJ1":0, "FFJ0":0,
           "MFJ3":0, "MFJ2":45, "MFJ1":48, "MFJ0":25,
           "RFJ3":0, "RFJ2":48, "RFJ1":49, "RFJ0":26,
           "LFJ4":0, "LFJ3":0, "LFJ2":48, "LFJ1":50, "LFJ0":26,
           "THJ4":9, "THJ3":18, "THJ2":0, "THJ1":12, "THJ0":-20}

AXES = dict(zip("XYZ",np.eye(3)))

TIP = np.array((0.,0.,.03105))

def frame(position,rotation=None):
    value=np.eye(4)
    value[:3,3]=position
    if rotation is not None:
        value[:3,:3]=rotation
    return value

def usd_matrix(value):
    return np.asarray(value).T.copy()

def point_at(pose,point):
    return pose[:3,:3] @ point + pose[:3,3]


@dataclass
class Joint:
    parent: str
    before: np.ndarray
    after: np.ndarray
    axis: np.ndarray | None
    slot: int | None
    path: str


class ArmModel:
    def __init__(self,stage):
        self.stage=stage
        self.labels=UR+tuple("robot0_"+key for key in FINGERS)
        self.revolutes=[None]*len(self.labels)
        self.lower=np.zeros(len(self.labels))
        self.upper=np.zeros(len(self.labels))
        self.joints={}
        self.routes={}
        self.base=ARM+"/base_link"
        cache=UsdGeom.XformCache()
        self.base_pose=usd_matrix(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self.base)))
        self.colliders={}
        self.hand_colliders={}
        bbox=UsdGeom.BBoxCache(0,["default","render","proxy","guide"])
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ARM),Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                body=prim
                while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    body=body.GetParent()
                if body:
                    entry=bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
                    if not entry.IsEmpty():
                        local=(np.linalg.inv(usd_matrix(cache.GetLocalToWorldTransform(body))) @
                               usd_matrix(cache.GetLocalToWorldTransform(prim)))
                        raw=np.array(list(product(*zip(entry.GetMin(),entry.GetMax()))))
                        points=raw @ local[:3,:3].T+local[:3,3]
                        path=str(body.GetPath())
                        self.colliders.setdefault(path,[]).append(points)
                        if path.startswith(HAND+"/"):
                            self.hand_colliders.setdefault(path,[]).append(points)
            if not prim.IsA(UsdPhysics.Joint):
                continue
            handle=UsdPhysics.Joint(prim)
            parent,child=handle.GetBody0Rel().GetTargets(),handle.GetBody1Rel().GetTargets()
            if not parent or not child:
                continue
            slot=axis=None
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute=UsdPhysics.RevoluteJoint(prim)
                slot=self.labels.index(prim.GetName())
                axis=AXES[revolute.GetAxisAttr().Get()]
                self.lower[slot]=np.radians(revolute.GetLowerLimitAttr().Get())
                self.upper[slot]=np.radians(revolute.GetUpperLimitAttr().Get())

            def local(pos,quat):
                return frame(pos,Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]).as_matrix())

            spec=Joint(str(parent[0]),local(handle.GetLocalPos0Attr().Get(),handle.GetLocalRot0Attr().Get()),
                       np.linalg.inv(local(handle.GetLocalPos1Attr().Get(),handle.GetLocalRot1Attr().Get())),
                       axis,slot,str(prim.GetPath()))
            self.joints[str(child[0])]=spec
            if slot is not None:
                self.revolutes[slot]=spec
        if None in self.revolutes or INDEX_PATH not in self.hand_colliders:
            raise RuntimeError("Incomplete UR5e/Shadow joint or collider mapping")

    def route(self,path):
        if path not in self.routes:
            joints=[]
            cursor=path
            while cursor!=self.base:
                spec=self.joints[cursor]
                joints.append(spec)
                cursor=spec.parent
            self.routes[path]=tuple(reversed(joints))
        return self.routes[path]

    def pose(self,q,path):
        pose=self.base_pose.copy()
        for j in self.route(path):
            pose=pose @ j.before
            if j.axis is not None:
                pose[:3,:3]=pose[:3,:3] @ Rotation.from_rotvec(j.axis*q[j.slot]).as_matrix()
            pose=pose @ j.after
        return pose

    def geometry(self,q,colliders):
        for path,parts in colliders.items():
            xf=self.pose(q,path)
            raw=np.concatenate(parts)
            yield path,raw @ xf[:3,:3].T+xf[:3,3]

