"""UR5e kinematics derived from the installed USD joint and mount frames."""

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

AXES = {"X": np.array([1.,0,0]), "Y": np.array([0,1.,0]), "Z": np.array([0,0,1.])}
ARM_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


def matrix(position, orientation):
    result = np.eye(4)
    result[:3, :3] = orientation
    result[:3, 3] = position
    return result


def joint_frame(position, quaternion):
    return matrix(position,Rotation.from_quat([*quaternion.GetImaginary(),quaternion.GetReal()]).as_matrix())


@dataclass(frozen=True)
class Joint:
    parent: str
    name: str
    origin: np.ndarray
    inverse_child_frame: np.ndarray
    axis: np.ndarray | None


class UR5eIK:
    def __init__(self, stage, metadata):
        self.limits = {}
        self.base_poses = {}
        self.last_result = {}
        self.chains = {}
        self.bases = {}
        cache = UsdGeom.XformCache()
        for side, arm in metadata["arms"].items():
            base = stage.GetPrimAtPath(arm["base"])
            self.bases[side] = np.asarray(cache.GetLocalToWorldTransform(base)).T.copy()
            self.base_poses[side] = {"path":arm["base"],"position":self.bases[side][:3,3].tolist()}
            by_child = {}
            for prim in Usd.PrimRange(stage.GetPrimAtPath(arm["root"])):
                if not prim.IsA(UsdPhysics.Joint):
                    continue
                joint = UsdPhysics.Joint(prim)
                a,b = joint.GetBody0Rel().GetTargets(),joint.GetBody1Rel().GetTargets()
                if not a or not b or (joint.GetJointEnabledAttr().HasAuthoredValue() and not joint.GetJointEnabledAttr().Get()):
                    continue
                if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() not in ARM_JOINTS:
                    continue
                axis = AXES[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()] if prim.IsA(UsdPhysics.RevoluteJoint) else None
                by_child[str(b[0])] = Joint(str(a[0]),prim.GetName(),
                    joint_frame(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                    np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),
                    axis)
            cursor = arm["hand"]
            chain = []
            while cursor != arm["base"]:
                record = by_child[cursor]
                chain.append(record)
                cursor = record.parent
            self.chains[side] = chain[::-1]
            self.limits[side] = tuple(np.array([
                math.radians(stage.GetPrimAtPath(arm["joint_paths"][str(i+1)])
                             .GetAttribute("physics:"+name).Get()) for i in range(6)
            ]) for name in ("lowerLimit","upperLimit"))

    def forward(self, side, positions):
        angles = dict(zip(ARM_JOINTS,positions))
        transform = self.bases[side]
        for joint in self.chains[side]:
            transform = transform@joint.origin
            if joint.axis is not None:
                turn = Rotation.from_rotvec(joint.axis*angles[joint.name]).as_matrix()
                transform = transform@matrix([0,0,0],turn)
            transform = transform@joint.inverse_child_frame
        return transform[:3,3],transform[:3,:3]

    def solve(self, side, position, orientation, before, *, attempts=1):
        p = np.asarray(position).reshape(3)
        orientation = Rotation.from_quat(np.roll(np.asarray(orientation),-1))
        lo,hi = self.limits[side]
        before = np.asarray(before,dtype=float)
        def residual(q):
            actual, matrix = self.forward(side,q)
            return np.r_[actual-p,.18*(Rotation.from_matrix(matrix).inv()*orientation).as_rotvec()]
        seeds = [before]
        if attempts > 1:
            for lift,elbow in ((-1.8,1.8),(-1.1,-1.7),(-.8,1.9),(-2.2,2.35)):
                for wrist in (-1.57,1.57):
                    for shoulder in (-.65,.65,-1.4,1.4):
                        seeds.append([shoulder,lift,elbow,-lift-elbow,wrist,0.])
        best = None
        for seed in seeds:
            sol = least_squares(residual,np.clip(seed,lo+.0002,hi-.0002),bounds=(lo,hi),
                                max_nfev=75,gtol=2e-10,ftol=1e-9,xtol=1e-9)
            err = float(np.linalg.norm(sol.fun))
            if best is None or err < best[0]:
                best = err,sol.x
            if (np.linalg.norm(sol.fun[:3]) < .00016 and np.linalg.norm(sol.fun[3:]) < .00025):
                self.last_result[side] = {"error":err,"q":sol.x.tolist()}
                return sol.x, True
        self.last_result[side] = {"error":best[0],"q":best[1].tolist(),"target_m":p.tolist()}
        return best[1], False

