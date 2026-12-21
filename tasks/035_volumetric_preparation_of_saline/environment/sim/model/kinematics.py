"""Forward chains use the assembled USD joint frames and physical joint limits."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, UsdPhysics

AXES = {k:v for k,v in zip("XYZ", np.eye(3))}
HAND = "/World/M6/Hand/"
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")

def quaternion(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

def transform(p, r):
    result = np.eye(4)
    result[:3,:3] = r.as_matrix()
    result[:3,3] = p
    return result

@dataclass
class Joint:
    name: str
    parent: str
    child: str
    frame: np.ndarray
    inverse: np.ndarray
    axis: np.ndarray | None
    limits: tuple | None

    @classmethod
    def read(cls, prim):
        j = UsdPhysics.Joint(prim)
        base = j.GetBody0Rel().GetTargets()
        child = j.GetBody1Rel().GetTargets()
        axis = prim.GetAttribute("physics:axis")
        lower = prim.GetAttribute("physics:lowerLimit")
        limits = None if not lower else (np.deg2rad(lower.Get()),np.deg2rad(prim.GetAttribute("physics:upperLimit").Get()))
        f0 = transform(j.GetLocalPos0Attr().Get(),quaternion(j.GetLocalRot0Attr().Get()))
        f1 = transform(j.GetLocalPos1Attr().Get(),quaternion(j.GetLocalRot1Attr().Get()))
        return cls(prim.GetName(),str(base[0]) if base else "",str(child[0]),f0,np.linalg.inv(f1), AXES[axis.Get()] if axis else None,limits)

    def follow(self, parent, angle=0):
        if self.axis is None:
            return parent @ self.frame @ self.inverse
        rotation = transform((0,0,0), Rotation.from_rotvec(self.axis*angle))
        return parent @ self.frame @ rotation @ self.inverse

class Kinematics:
    def __init__(self, stage, root="/World/M6"):
        self.wrist = root+"/Hand/r_wrist"
        joints=[Joint.read(p) for p in stage.Traverse() if str(p.GetPath()).startswith(root+"/")
                and p.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(p).GetBody1Rel().GetTargets()]
        self.by_child={j.child:j for j in joints}
        self.arm = self.chain(self.wrist, root+"/base_link")
        self.moving = [j for j in self.arm if j.axis is not None]
        self.bounds = np.array([j.limits for j in self.moving]).T
        self.digits = {name:self.chain(root+"/Hand/r_"+name+"_tip",self.wrist) for name in FINGERS}
        self.digit_joints = {name:[j for j in chain if j.axis is not None] for name,chain in self.digits.items()}
        self.base=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root+"/base_link"))).T
        assert len(self.moving)==7 and all(len(a)==4 for a in self.digit_joints.values())

    def chain(self, child, stop):
        out=[]
        while child!=stop:
            joint=self.by_child[child]
            out.insert(0,joint)
            child=joint.parent
        return out

    @staticmethod
    def follow(chain, base, angles):
        angles=iter(angles)
        for j in chain:
            base=j.follow(base,next(angles) if j.axis is not None else 0.)
        return base

    def forward(self, q):
        return self.follow(self.arm,self.base,q)

    def solve(self, target, q, retry=False,tolerance=.004,joint_margin=None):
        desired=Rotation.from_matrix(target[:3,:3])
        lower,upper=self.bounds
        if joint_margin is not None:
            lower=lower+joint_margin
            upper=upper-joint_margin
        start=np.clip(q, lower+1e-6,upper-1e-6)
        rng=np.random.default_rng(482)
        seeds=[start]+([rng.uniform(lower*.82,upper*.82) for _ in range(18)] if retry else [])
        best=None
        for seed in seeds:
            def error(x):
                actual=self.forward(x)
                return np.r_[(actual[:3,3]-target[:3,3])*7.,(Rotation.from_matrix(actual[:3,:3])*desired.inv()).as_rotvec(),(x-start)*.0001]
            result=least_squares(error,seed,bounds=(lower,upper),max_nfev=72,ftol=2e-8,gtol=2e-8,xtol=2e-8)
            mismatch=np.linalg.norm(error(result.x)[:6])
            if best is None or mismatch<best[0]:
                best=mismatch,result.x
            if mismatch<tolerance:
                return result.x
        raise ValueError(f"Wrist IK residual {best[0]:.5f} at {target[:3,3]}")

