"""Geometry-based cup grasp, arm targets, and actual axis-aligned valve pushes."""
from dataclasses import dataclass
from math import pi

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

from .hydraulics import SPOUT
from .kinematics import RobotModel,pose,matrix
from .scene import CATCH_PATH,FILL_PATH,FRAME_PATH


@dataclass
class Grasp:
    fingers: dict
    release: dict
    offset: np.ndarray
    rotation: np.ndarray
    fit_m: float


def rotation_z(theta):
    return Rotation.from_rotvec([0,0,theta]).as_matrix()


def grasp_rotation(side):
    sign=1 if side=="right" else -1
    return np.array([[-sign,0,0],[0,0,1],[0,sign,0]])


def cup_grasp(model,side):
    sign=1 if side=="right" else -1
    # The thumb pushes from the approach side; the long fingers wrap the opposite side.
    fingers=("thumb","index","middle","ring","pinky")
    chains={d:model.chain(model.flange(side).replace(f"{side}_hand_flange",f"{side}_{d}_elastomer"),model.flange(side))[1] for d in fingers}
    joints=[j for d in fingers for j in chains[d] if j.axis is not None]
    name_to_index={j.name:i for i,j in enumerate(joints)}
    lower=np.array([j.lower for j in joints])+.001
    upper=np.array([j.upper for j in joints])-.001
    def forward(d,q):
        local=np.eye(4)
        for j in chains[d]:
            local=local@j.move(q[name_to_index[j.name]] if j.axis is not None else 0.)
        # Pad surfaces, located from their collision mesh extents in elastomer frame.
        pad=np.array([0.,-.018,-.0058]) if d!="thumb" else np.array([0.,-.019,-.010])
        return local[:3,:3]@pad+local[:3,3], -local[:3,2]

    start=np.array([.24 if j.name.endswith(("FE","PIP")) else .10 if j.name.endswith(("IP","DIP")) else 0 for j in joints])
    for i,j in enumerate(joints):
        if j.name.endswith("thumb_CMC_AA"):
            start[i]=.30
    start=np.clip(start,lower,upper)
    rng=np.random.default_rng(42)
    pad_offsets={"thumb":-.012,"index":.009,"middle":-.008,"ring":-.024,"pinky":-.033}
    angles={"thumb":-1.16,"index":1.35,"middle":1.48,"ring":1.65,"pinky":1.94}
    weights={"thumb":1.,"index":1.,"middle":1.,"ring":.62,"pinky":.36}
    def residual(x,target_r=.0215):
        q,c=x[:-3],x[-3:]
        out=[]
        for d in fingers:
            p,n=forward(d,q)
            angle=angles[d]
            radial=np.array([np.cos(angle),0.,np.sin(angle)])
            delta=p-c-target_r*radial-np.array([0.,sign*pad_offsets[d],0.])
            out.extend(145*weights[d]*delta)
            out.append((.45 if d=="thumb" else .13)*weights[d]*(n@radial+1.))
        out.extend(.08*(q-start))
        out.extend(7*(c-[.049,sign*.013,.152]))
        return np.array(out)
    limits=(np.r_[lower,[.031,-.035,.134]],np.r_[upper,[.078,.035,.184]])
    guesses=[start]+[np.clip(start+rng.normal(0,.26,len(start)),lower,upper) for _ in range(3)]
    results=[least_squares(residual,np.r_[x,[.05,sign*.012,.153]],bounds=limits,max_nfev=90) for x in guesses]
    result=min(results,key=lambda ans:ans.cost)
    q,c=result.x[:-3],result.x[-3:]
    fit={}
    for d in fingers:
        p,n=forward(d,q)
        fit[d]=[np.round(p-c,5).tolist(),round(float(np.linalg.norm((p-c)[[0,2]])),5),np.round(n,3).tolist()]
    print("GRASP",side,"center",c,"fit",fit,flush=True)
    def release_residual(candidate):
        out=[]
        for d in fingers:
            p,_=forward(d,candidate)
            a=angles[d]
            # Open radially at constant height before the wrist leaves the cup.
            target=c+np.array([.038*np.cos(a),sign*pad_offsets[d],.038*np.sin(a)])
            out.extend(125*(p-target))
        out.extend(.09*(candidate-q))
        return np.array(out)
    release=least_squares(release_residual,q,bounds=(lower,upper),max_nfev=75).x
    return Grasp(dict(zip(name_to_index,q)),dict(zip(name_to_index,release)),c,grasp_rotation(side),float(result.cost))


def cup_transform(grasp,foot,cup_rotation):
    rot=cup_rotation @ grasp.rotation
    center=np.asarray(foot)+cup_rotation@[0,0,.054]
    return pose(center - rot @ grasp.offset,rot)


def optimal_start(model,side,target,preferred=None):
    rng=np.random.default_rng(602)
    seeds=[np.array(s) for s in ([0,.45,0,-1.30,0,.40,0],[0,-.45,0,-1.3,0,-.4,0],
                                [1,0,0,-1.5,.3,.5,0],[-1,0,0,-1.5,-.3,-.5,0])]
    if preferred is not None:
        seeds.insert(0,np.asarray(preferred))
    seeds += [rng.uniform([j.lower*.7 for j in model.arm(side)],[j.upper*.7 for j in model.arm(side)]) for _ in range(8)]
    best=None
    for seed in seeds:
        q,error,angle=model.solve(side,target,seed)
        if best is None or error+angle*.1 < best[1]+best[2]*.1:
            best=(q,error,angle)
        if error < .0015 and angle < .025:
            break
    return best


def open_hand(grasp):
    return {name:0. for name in grasp.fingers}


