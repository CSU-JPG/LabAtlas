"""Joint frames and gripper geometry for the two native ARX arms."""

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

ROOT = "/World/ARX"

SIDES = ("left", "right")

JOINTS = tuple(f"joint{i}" for i in range(1, 9))

AXES = dict(zip("XYZ", np.eye(3)))

LIMITS = np.deg2rad([[-150, 0, 0, -90, -90, -120], [180, 210, 180, 90, 90, 120]])

TCP = np.array([.14657, -.000002, -.000244])

REST_GAP = .000807

OPEN_GAP = .055

def arm_path(side):
    return f"{ROOT}/{side.capitalize()}Arm"

def fingers(side):
    return tuple(arm_path(side) + f"/link{i}" for i in (7, 8))

def rot(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()])

def joint(stage, side, name):
    return stage.GetPrimAtPath(arm_path(side) + "/joints/" + name)

def travel(gap):
    return float(np.clip((gap - REST_GAP)/2, 0.0, .044))

class Kinematics:
    def __init__(self, stage, side):
        path = arm_path(side)
        base = stage.GetPrimAtPath(path+"/base_link")
        world = UsdGeom.XformCache().GetLocalToWorldTransform(base)
        self.base_position = np.array(world.ExtractTranslation())
        self.base_rotation = rot(world.ExtractRotationQuat())
        self.frames = []
        bounds = []
        parent = base.GetPath()
        for name in JOINTS[:6]:
            ax = UsdPhysics.RevoluteJoint(joint(stage,side,name))
            if ax.GetBody0Rel().GetTargets() != [parent]:
                raise RuntimeError(f"{side} unexpected USD chain at {name}")
            parent, = ax.GetBody1Rel().GetTargets()
            self.frames.append((
                np.array(ax.GetLocalPos0Attr().Get()), rot(ax.GetLocalRot0Attr().Get()),
                np.array(ax.GetLocalPos1Attr().Get()), rot(ax.GetLocalRot1Attr().Get()).inv(),
                AXES[str(ax.GetAxisAttr().Get())],
            ))
            bounds.append(np.deg2rad([ax.GetLowerLimitAttr().Get(),ax.GetUpperLimitAttr().Get()]))
        self.lower = np.maximum(np.array(bounds)[:,0], LIMITS[0])
        self.upper = np.minimum(np.array(bounds)[:,1], LIMITS[1])
        self.side, self.wrist = side, str(parent)

    def frames_at(self, q, *, axes=False):
        pos, rotation = self.base_position.copy(), self.base_rotation
        frames, pivots, vectors = {}, [], []
        for i,(angle,(p0,r0,p1,r1,axis)) in enumerate(zip(q,self.frames),1):
            pos = pos + rotation.apply(p0)
            rotation = rotation*r0
            if axes:
                pivots.append(pos)
                vectors.append(rotation.apply(axis))
            rotation = rotation*Rotation.from_rotvec(axis * angle)*r1
            pos = pos - rotation.apply(p1)
            frames[f"link{i}"] = (pos,rotation)
        return (frames, np.array(pivots), np.array(vectors)) if axes else frames

    def forward(self, q, jacobian=False):
        if jacobian:
            frames,pivots,vectors = self.frames_at(q,axes=True)
        else:
            frames = self.frames_at(q)
        pos, rotation = frames["link6"]
        tcp = pos + rotation.apply(TCP)
        if jacobian:
            return tcp, rotation, np.cross(vectors, tcp-pivots).T, vectors.T
        return tcp,rotation

class Arm:
    def __init__(self, view, kin, home):
        self.view, self.kin = view, kin
        names = [str(p) for p in view.dof_paths[0]]
        prefix = arm_path(kin.side)+"/"
        mapping = {p.rsplit("/",1)[-1]:i for i,p in enumerate(names) if p.startswith(prefix)}
        if set(mapping) != set(JOINTS) or view.num_dofs != 16 or len(view)!=1:
            raise RuntimeError(f"Unexpected ARX articulation DOFs {names}")
        self.joints = [mapping[n] for n in JOINTS[:6]]
        self.jaws = [mapping[n] for n in JOINTS[6:]]
        self.target = np.array(home)
        self.gap = OPEN_GAP
