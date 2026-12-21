"""Conservative arm envelope screening against the authored workcell."""
import itertools
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from .apparatus import MIXER
from .kinematics import matrix
from .robot import ARMS

CORNERS=np.asarray(list(itertools.product((0.,1.),repeat=3)))


def aabb_limits(cache,prim,body=None):
    bbox=cache.ComputeRelativeBound(prim,body) if body else cache.ComputeWorldBound(prim)
    box=bbox.ComputeAlignedRange()
    return np.asarray(box.GetMin()),np.asarray(box.GetMax())


class Envelope:
    def __init__(self,stage,model):
        self.model=model
        cache=UsdGeom.BBoxCache(0,["default","render","guide"])
        self.obstacles=[]
        for label in ("Drive_head","Sloping_control_fascia","Rolled_bottom_tray","Cheek_L","Cheek_R",
                      "Rear_enclosure","Top_lid"):
            prim=stage.GetPrimAtPath(MIXER+"/"+label)
            self.obstacles.append((label,*aabb_limits(cache,prim)))
        self.obstacles.append(("worktop",*aabb_limits(cache,stage.GetPrimAtPath("/World/WorktopCollision"))))
        self.arm={}
        self.arm_cylinders={}
        transforms=UsdGeom.XformCache()
        for side,path in ARMS.items():
            proxies=[]
            cylinders=[]
            for i in range(1,8):
                body=stage.GetPrimAtPath(f"{path}/link{i}")
                for prop in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
                    if not prop.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    low,high=aabb_limits(cache,prop,body)
                    proxies.append((str(body.GetPath()),low+CORNERS*(high-low)))
                    profile=None
                    if prop.IsA(UsdGeom.Cylinder):
                        shape=UsdGeom.Cylinder(prop)
                        relative=matrix(transforms.GetLocalToWorldTransform(prop)*
                                        transforms.GetLocalToWorldTransform(body).GetInverse())
                        profile=(relative,"XYZ".index(shape.GetAxisAttr().Get()),
                                 shape.GetHeightAttr().Get()/2,shape.GetRadiusAttr().Get())
                    cylinders.append(profile)
            self.arm[side]=proxies
            self.arm_cylinders[side]=cylinders

    def clearance(self,side,angles):
        result=(float("inf"),None,None)
        transforms={}
        for body,points in self.arm[side]:
            if body not in transforms:
                transforms[body]=self.model.fk(body,angles)
            transform=transforms[body]
            xyz=points@transform[:3,:3].T+transform[:3,3]
            lo,hi=xyz.min(axis=0),xyz.max(axis=0)
            for label,lower,upper in self.obstacles:
                diff=np.maximum(lower-hi,lo-upper)
                d=np.linalg.norm(np.maximum(diff,0.)) if np.any(diff>0) else np.max(diff)
                if d<result[0]:
                    result=(float(d),body,label)
        return result
