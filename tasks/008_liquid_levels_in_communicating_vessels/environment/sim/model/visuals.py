"""Render the same state used by the hydraulic model and the online checker."""
from math import pi
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .hydraulics import CUP_FLOOR, CUP_RADIUS, CUP_RIM, GRAVITY, _SAMPLES, _CELL, cup_exit
from .scene import FRAME_PATH, FILL_PATH, CATCH_PATH
from .usd_tools import material

N = 40
ANGLE = np.arange(N) * 2*pi/N
CIRCLE = np.c_[np.cos(ANGLE),np.sin(ANGLE)]


def bind(prim,water):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(water)
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(False)


class Rings:
    def __init__(self,stage,path,count,mat):
        self.mesh=UsdGeom.Mesh.Define(stage,path)
        faces=[(i*N+k,i*N+(k+1)%N,(i+1)*N+(k+1)%N,(i+1)*N+k) for i in range(count-1) for k in range(N)]
        faces+=[tuple(range(N-1,-1,-1)),tuple(range((count-1)*N,count*N))]
        self.mesh.CreateFaceVertexCountsAttr().Set([len(x) for x in faces])
        self.mesh.CreateFaceVertexIndicesAttr().Set([i for face in faces for i in face])
        self.mesh.CreateSubdivisionSchemeAttr().Set("none")
        self.mesh.CreateDoubleSidedAttr().Set(False)
        bind(self.mesh.GetPrim(),mat)

    def points(self,points):
        pts = np.asarray(points,dtype=np.float32).reshape(-1,3)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
        self.mesh.GetExtentAttr().Set([Gf.Vec3f(*pts.min(axis=0).tolist()),Gf.Vec3f(*pts.max(axis=0).tolist())])

    def hide(self,state):
        self.mesh.GetVisibilityAttr().Set("invisible" if state else "inherited")


def ring(x,y,z,r):
    return np.c_[x+r*CIRCLE[:,0],y+r*CIRCLE[:,1],np.broadcast_to(z,(N,))]


class LiquidVisuals:
    def __init__(self,stage,state,frame,show_cups=True):
        self.state=state
        self.frame=np.asarray(frame)
        self.receiver_body = stage.GetPrimAtPath(CATCH_PATH)
        self.water=material(stage,"/World/WaterMaterial",(.86,.11,.053),.035,1.333,.020)
        path=FRAME_PATH+"/Water"
        self.columns=[Rings(stage,path+f"/Branch_{i}",65,self.water) for i in range(4)]
        self.manifold=Rings(stage,path+"/Manifold",2,self.water)
        z=state.geo["axis_z_m"]
        radius=state.geo["manifold_inner_radius_m"]-.00012
        pts=[ring(0,z,x,radius)[:,[2,0,1]] for x in state.geo["manifold_endpoints_m"]]
        self.manifold.points(pts)
        self.source=Rings(stage,FILL_PATH+"/Water",2,self.water) if show_cups else None
        self.receiver=Rings(stage,CATCH_PATH+"/Water",2,self.water) if show_cups else None
        self.up_stream=Rings(stage,path+"/FillStream",6,self.water)
        self.down_stream=Rings(stage,path+"/DrainStream",2,self.water)
        self.receiver_stream = Rings(stage, path + "/ReceiverSpillStream", 2, self.water)
        self.receiver_stream.hide(True)
        self.up_stream.hide(True)
        self.down_stream.hide(True)

    @staticmethod
    def cup(liquid,volume,up):
        liquid.hide(volume < .00000002)
        if volume < .00000002:
            return
        radius=CUP_RADIUS-.00014
        tip=CUP_RIM-.0015
        up=np.asarray(up)
        if up[2] < .03:
            # A rotating cup only retains a thin transient film past the horizontal.
            liquid.hide(True)
            return
        sample=_SAMPLES@up[:2]
        lo=float(sample.min())+CUP_FLOOR*up[2]
        hi=float(sample.max())+tip*up[2]
        for _ in range(17):
            mid=(lo+hi)*.5
            h=np.clip((mid-sample)/up[2],CUP_FLOOR,tip)
            if (h-CUP_FLOOR).sum()*_CELL < volume:
                lo=mid
            else:
                hi=mid
        surface=np.clip((hi-(CIRCLE*radius)@up[:2])/up[2],CUP_FLOOR+.00008,tip)
        liquid.points([ring(0,0,CUP_FLOOR+.00005,radius),ring(0,0,surface,radius)])
        return float(hi)

    def update(self,rot=None,receiver_present=True):
        st=self.state
        for mesh,b,z in zip(self.columns,st.branches,st.heights):
            levels=np.linspace(st.geo["axis_z_m"],z,65)
            mesh.points([ring(x,y,h,r-.00012) for h,(x,y,r) in zip(levels,[b.cross_section(h) for h in levels])])
        receiver_height = 0.
        receiver_up = np.array([0., 0., 1.])
        pose = None
        if self.receiver_body:
            pose = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(self.receiver_body))
            receiver_height = pose[3, 2] - self.frame[2]
            receiver_up = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        receiver_level = CUP_FLOOR + st.receiver / (pi * CUP_RADIUS**2)
        if self.source is not None:
            self.cup(self.source,st.source,rot[2] if rot is not None else [0,0,1])
            level = self.cup(self.receiver, st.receiver, receiver_up)
            if level is not None:
                receiver_level = level
        self.up_stream.hide(st.fill_rate < 1.2e-8)
        if st.fill_rate >= 1.2e-8:
            x,y,z=st.source_lip-self.frame
            levels = np.linspace(st.geo["funnel_center_m"][2]-.012,z,6)
            speeds = np.sqrt(.32**2 + 2*GRAVITY*(z-levels))
            radii = np.sqrt(st.fill_rate/(pi*speeds))
            self.up_stream.points([ring(x,y,h,r) for h,r in zip(levels,radii)])
        self.down_stream.hide(st.outflow < 1e-10)
        if st.outflow >= 1e-10:
            x,y,z=st.geo["outlet_m"]
            surface = receiver_height + receiver_level if receiver_present else .001
            self.down_stream.points([ring(x,y,min(surface,z-.001),.0011),ring(x,y,z,.0018)])
        spilling = pose is not None and st.receiver_spill >= 1e-10
        self.receiver_stream.hide(not spilling)
        if spilling:
            frame_to_world = pose[:3, :3]
            lip = cup_exit(frame_to_world.T) @ frame_to_world + pose[3, :3] - self.frame
            x, y, z = lip
            floor = min(.001, z - .001)
            self.receiver_stream.points([ring(x,y,floor,.0007),ring(x,y,z,.0013)])

