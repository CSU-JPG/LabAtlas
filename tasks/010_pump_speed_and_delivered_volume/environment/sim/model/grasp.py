"""Read the manufacturer's collision surfaces for fingertip planning."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from .kinematics import matrix, pose
from .robot import HANDS

HORIZONTAL = np.array([[0,-1,0],[0,0,-1],[1,0,0]],dtype=float)


def hand_names(model,side):
    return sorted(n for n in model.joints if n.startswith(side[0]+"_"))


def finger_solids(model,side,fingers,wrist=False,include_pads=False,sampled=True):
    cache=UsdGeom.XformCache()
    shapes=[]
    hand=model.stage.GetPrimAtPath(HANDS[side])
    for body in hand.GetChildren():
        name=body.GetName()
        is_finger=any(name.startswith(side[0]+"_"+f+"_") for f in fingers)
        is_wrist=wrist and name in {side[0]+suffix for suffix in ("_mount","_wrist","_palm")}
        if not (is_finger or is_wrist):
            continue
        if not body.HasAPI(UsdPhysics.RigidBodyAPI) or ("_tip_sensor_frame" in name and not include_pads):
            continue
        inverse=cache.GetLocalToWorldTransform(body).GetInverse()
        for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float)
                # Preserve circumferential detail in the local bevelled-link mesh.
                if sampled:
                    points=points[::max(1,len(points)//54)]
                offset=matrix(cache.GetLocalToWorldTransform(p)*inverse)
                world=points@offset[:3,:3].T+offset[:3,3]
                shapes.append((str(body.GetPath()),world))
    return shapes


def grip_pose(center,rotation,grip_position):
    return pose(grip_position-rotation@center,rotation)
