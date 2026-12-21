"""Forward and inverse kinematics from the mounted Marvin/Wave USD joint frames."""
from dataclasses import dataclass
import math

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROBOT = "/World/Marvin"
AXIS = dict(zip("XYZ", np.eye(3)))
PAD_OFFSET = {"index":(0.,-.0185,-.0063), "thumb":(0.,-.0200,-.0070)}


def matrix(position, rotation):
    value = np.eye(4)
    value[:3,:3] = rotation.as_matrix()
    value[:3,3] = position
    return value


def unit(vector):
    return vector / np.linalg.norm(vector)


def transform(cache, stage, path):
    return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T.copy()


def joint_frame(pos, quat):
    return matrix(pos, Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]))


@dataclass(frozen=True)
class Link:
    name: str
    parent: str
    begin: np.ndarray
    end: np.ndarray
    axis: np.ndarray | None
    limits: tuple | None


class Marvin:
    def __init__(self, stage, side):
        self.side = side
        self.root = ROBOT+"/base_link"
        cache = UsdGeom.XformCache()
        self.base = transform(cache,stage,self.root)
        hand = "Hand" if side == "right" else "LeftHand"
        self.flange = f"{ROBOT}/{hand}/{side}_hand_flange"
        self.pad = {digit:f"{ROBOT}/{hand}/{side}_{digit}_elastomer" for digit in PAD_OFFSET}
        self.arm_names = [f"{side}_joint{i}" for i in range(1,8)]
        self.paths = {}
        self.links = {}
        self.joints = {}
        self.chains = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parents or not children:
                continue
            name = prim.GetName()
            rev = UsdPhysics.RevoluteJoint(prim)
            link = Link(name,str(parents[0]),
                        joint_frame(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                        np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),
                        AXIS[rev.GetAxisAttr().Get()] if rev else None,
                        tuple(np.deg2rad([rev.GetLowerLimitAttr().Get(),rev.GetUpperLimitAttr().Get()])) if rev else None)
            self.links[str(children[0])] = link
            self.joints[name] = link
            self.paths[name] = str(prim.GetPath())
        self.stage = stage
        self.cache = cache
        self.arm_chain = self.chain(self.flange)
        self.pad_chain = {digit:self.chain(path)[len(self.arm_chain):] for digit,path in self.pad.items()}
        self.lower, self.upper = np.asarray([self.joints[n].limits for n in self.arm_names]).T

    def chain(self, path):
        if path not in self.chains:
            chain = []
            node = path
            while node != self.root:
                link = self.links.get(node)
                if link is None:
                    parent = str(self.stage.GetPrimAtPath(node).GetParent().GetPath())
                    relative = np.linalg.inv(transform(self.cache,self.stage,parent)) @ transform(self.cache,self.stage,node)
                    link = Link(node,parent,relative,np.eye(4),None,None)
                chain.append(link)
                node = link.parent
            self.chains[path] = chain[::-1]
        return self.chains[path]

    def follow(self, chain, base, values):
        result = base
        for joint in chain:
            angle = values.get(joint.name,0.)
            if joint.axis is not None and angle:
                spin = matrix((0,0,0),Rotation.from_rotvec(angle * joint.axis))
                result = result @ joint.begin @ spin @ joint.end
            else:
                result = result @ joint.begin @ joint.end
        return result

    def forward(self, q, path=None):
        return self.follow(self.chain(path) if path else self.arm_chain,self.base,dict(zip(self.arm_names,q)))

    def local_pads(self, hand):
        values = {f"{self.side}_{k}":v for k,v in hand.items()}
        poses = {digit:self.follow(chain,np.eye(4),values) for digit,chain in self.pad_chain.items()}
        return {digit: pose[:3,:3]@PAD_OFFSET[digit]+pose[:3,3] for digit,pose in poses.items()}, poses

    def solve(self, goal, initial, *, restart=False):
        goal_rotation = Rotation.from_matrix(goal[:3,:3])
        def objective(q):
            current = self.forward(q)
            residual = (goal_rotation.inv()*Rotation.from_matrix(current[:3,:3])).as_rotvec()
            return np.r_[current[:3,3]-goal[:3,3],.16*residual,.002*(q-initial)]
        seeds = [initial]
        if restart:
            rng = np.random.default_rng(88)
            seeds += list(rng.uniform(self.lower*.87,self.upper*.87,(26,7)))
        for seed in seeds:
            result = least_squares(objective,np.clip(seed,self.lower+.0001,self.upper-.0001),
                                   bounds=(self.lower,self.upper),max_nfev=90,ftol=2e-7,gtol=2e-7)
            if np.linalg.norm(result.fun[:3]) < .003 and np.linalg.norm(result.fun[3:6]) < .003:
                return result.x
        raise RuntimeError(f"{self.side} flange unreachable at {goal[:3,3].round(4)}")

    def pinch(self, width, reference=None):
        names = ("index_MCP_FE","index_MCP_AA","index_PIP","index_DIP",
                 "thumb_CMC_FE","thumb_CMC_AA","thumb_MCP_FE","thumb_MCP_AA","thumb_IP")
        a,b = np.asarray([self.joints[f"{self.side}_{key}"].limits for key in names]).T
        # Largest coupled abductions at high flexion intersect the palm's
        # physical envelope. Keep the grasp in the measured free-drive region.
        a[1],b[1]=-.04,.125
        b[4]=1.35
        a[5],b[5]=-.32,-.12

        def losses(q):
            points,poses = self.local_pads(dict(zip(names,q)))
            displacement = points["thumb"]-points["index"]
            axis = unit(displacement)
            index, thumb = (poses[k][:3,2] for k in ("index","thumb"))
            direction=axis if ref_axis is None else ref_axis
            result=np.r_[2.2*(displacement-width*direction),.019*(axis+index),.019*(axis-thumb),
                         .032*axis[2], .007*(q-seed)]
            if ref_axis is not None:
                result=np.r_[result,.65*((points["thumb"]+points["index"])/2-ref_center)]
            return result
        seed = np.array([.60,.08,1.05,.14,.80,-.17,.48,-.03,.08])
        ref_axis=None
        if reference:
            seed=np.array([reference[name] for name in names])
            ref_points,_=self.local_pads(reference)
            ref_axis=unit(ref_points["thumb"]-ref_points["index"])
            ref_center=(ref_points["thumb"]+ref_points["index"])/2
        result = least_squares(losses,np.clip(seed,a+.001,b-.001),bounds=(a,b),max_nfev=190)
        hand = dict(zip(names,result.x))
        for digit in ("middle","ring","pinky"):
            for joint, amount in [("MCP_FE",.77),("MCP_AA",0.),("PIP",.78),("DIP",.55)]:
                hand[f"{digit}_{joint}"] = amount
        return hand, result.fun

    def grasp_goal(self, point, hand, swing=0.):
        pts,_ = self.local_pads(hand)
        x = unit(pts["thumb"]-pts["index"])
        # Align the pad pair to the two flat faces of the driver. Turn the
        # palm's longitudinal axis toward the work, orthogonal to the pinch.
        z = unit(np.array([0,0,1])-x*x[2])
        y = np.cross(z,x)
        local = np.column_stack((x,y,z))
        hand_side=1. if self.side=="right" else -1.
        desired = np.column_stack(([hand_side,0,0],[0,0,-hand_side],[0,1.,0]))
        tilt = Rotation.from_rotvec([swing,0.,0.]).as_matrix()
        orientation = tilt @ desired @ local.T
        midpoint = (pts["thumb"]+pts["index"])/2
        return matrix(point-orientation@midpoint,Rotation.from_matrix(orientation))
