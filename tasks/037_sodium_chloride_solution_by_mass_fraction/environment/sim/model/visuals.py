"""Render the same process state used by the scale, meniscus and transfer judge."""

import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .liquid_mesh import beaker_water, COUNTS, INDICES
from .process import VESSELS, Z
from .scene import PAN, mesh, material

ROOT="/World/MaterialState"
SEGMENTS=("abcdef","bc","abdeg","abcdg","bcfg","acdfg","acdefg","abc","abcdefg","abcdfg")
SIDES=48
ANGLES=np.arange(SIDES)*2*math.pi/SIDES
RING=np.c_[np.cos(ANGLES),np.sin(ANGLES)]


def water_material(stage):
    path=ROOT+"/ClearLiquid"
    existing = UsdShade.Material.Get(stage, path)
    if existing:
        shader, _, _ = existing.ComputeSurfaceSource("mdl")
        if shader and shader.GetSourceAssetSubIdentifier("mdl") == "OmniSurfaceBase":
            return existing
    m=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+"/Optics")
    shader.CreateImplementationSourceAttr("sourceAsset")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"),"mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass","mdl")
    shader.CreateInput("glass_ior",Sdf.ValueTypeNames.Float).Set(1.333)
    shader.CreateInput("glass_color",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.999,.999,.999))
    shader.CreateInput("thin_walled",Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("frosting_roughness",Sdf.ValueTypeNames.Float).Set(.021)
    m.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out",Sdf.ValueTypeNames.Token))
    return m


def set_mesh(node, points):
    point=np.asarray(points,dtype=np.float32)
    node.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(point))
    node.GetExtentAttr().Set([Gf.Vec3f(*map(float,point.min(axis=0))),Gf.Vec3f(*map(float,point.max(axis=0)))])


def _tube(n,rings):
    faces=[]
    for index in range(rings-1):
        for i in range(n):
            j=(i+1)%n
            faces.append((index*n+i,index*n+j,(index+1)*n+j,(index+1)*n+i))
    return faces


class Visuals:
    def __init__(self,stage,process):
        self.stage=stage
        UsdGeom.Xform.Define(stage,ROOT)
        liquid=water_material(stage)
        salt=material(stage,ROOT+"/NaCl",(.91,.91,.90),.43)
        layer_faces=_tube(SIDES,2)+[tuple(reversed(range(SIDES)))]
        layer_faces.extend((2*SIDES,SIDES+i,SIDES+(i+1)%SIDES) for i in range(SIDES))
        self.liquids={}
        self.basic_counts = [len(face) for face in layer_faces]
        self.basic_indices = [vertex for face in layer_faces for vertex in face]
        self.use_rounded_water = bool(stage.GetPrimAtPath("/World/LightingReview"))
        self.rounded_water_active = False
        self.shown={}
        for n,v in VESSELS.items():
            if n=="boat":
                continue
            path=ROOT+"/Liquid_"+n
            graph=mesh(stage,path,np.zeros((2*SIDES+1,3)),layer_faces,liquid)
            graph.GetDoubleSidedAttr().Set(False)
            # The frozen preview may carry face-corner normals for a different topology.
            graph.GetNormalsAttr().Block()
            primvars = UsdGeom.PrimvarsAPI(graph)
            fast_shadow = primvars.GetPrimvar("enableFastRefractionShadow")
            if not fast_shadow or not fast_shadow.HasValue():
                primvars.CreatePrimvar("enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(False)
            self.liquids[n]=graph
        self.stock_bed = mesh(stage, ROOT + "/NaClSourceBed",
                              np.zeros((2 * SIDES + 1, 3)), layer_faces, salt)
        self.flow={}
        for n in process.last_rate:
            if n in ("boat","spoon"):
                continue
            path=ROOT+"/Stream_"+n
            data=mesh(stage,path,np.zeros((11*10,3)),_tube(10,11),liquid)
            self.flow[n]=data
        self.salt={}
        for n in ("spoon","boat","stock","falling"):
            points=UsdGeom.Points.Define(stage,ROOT+"/Crystals_"+n)
            UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(salt)
            points.CreateDisplayColorAttr([(0.96,0.96,0.95)])
            points.CreateWidthsAttr([])
            points.CreatePointsAttr([])
            self.salt[n]=points
        seed=np.random.default_rng(120)
        a=seed.uniform(0,2*math.pi,520)
        b=np.sqrt(seed.uniform(0,1,520))
        self.crystal_distribution=np.c_[np.cos(a)*b,np.sin(a)*b,seed.uniform(0,1,len(a))]
        self.scales=[]
        self.previous=None
        panel=PAN+"/FrontPanel"
        for index in range(6):
            nodes={}
            for letter in "abcdefg":
                p=stage.GetPrimAtPath(f"{panel}/Digit{index}_{letter}")
                if p.IsValid():
                    nodes[letter]=UsdGeom.Imageable(p)
            self.scales.append(nodes)
        self.decimals=[]
        for prim in stage.GetPrimAtPath(panel).GetChildren():
            if "decimal" in prim.GetName().lower() or "point" in prim.GetName().lower():
                self.decimals.append(UsdGeom.Imageable(prim))

    def visible(self, node, visible):
        key=str(node.GetPath())
        if self.shown.get(key)!=visible:
            node.GetVisibilityAttr().Set("inherited" if visible else "invisible")
            self.shown[key]=visible

    def display_scale(self,value):
        if value==self.previous:
            return
        self.previous=value
        text=f"{abs(value):.2f}".replace(".","").rjust(6)
        if value<-.005:
            text=text.replace(" ","-",1)
        for letter,nodes in zip(text,self.scales):
            segments=SEGMENTS[int(letter)] if letter.isdigit() else "g" if letter=="-" else ""
            for k,node in nodes.items():
                self.visible(node,k in segments)

    def still_liquid(self,n,v,volume,tick,process,p,r):
        node=self.liquids[n]
        show=volume>.005
        self.visible(node,show)
        if not show:
            return
        up = r.inv().apply(Z)
        if self.use_rounded_water and n == "water":
            profile = beaker_water(volume) if up[2] > .99995 else None
            if profile is not None:
                points, normals = profile
                if not self.rounded_water_active:
                    node.GetFaceVertexCountsAttr().Set(COUNTS)
                    node.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(INDICES.astype(np.int32)))
                    node.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
                node.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(r.apply(normals).astype(np.float32)))
                set_mesh(node, p + r.apply(points))
                self.rounded_water_active = True
                return
            if self.rounded_water_active:
                node.GetFaceVertexCountsAttr().Set(self.basic_counts)
                node.GetFaceVertexIndicesAttr().Set(self.basic_indices)
                node.GetNormalsAttr().Block()
                self.rounded_water_active = False
        rr=v.inner_radius+.00002
        xy=rr*RING
        hh=v.mouth_z-v.floor_z-.0005
        avg=volume*1e-6/(math.pi*v.inner_radius**2)
        height=max(.000015,min(hh,avg))
        if up[2]>.10:
            tilt=-xy@up[:2]/up[2]
            center=height
            # Solve the local height distribution about the measured gravity axis.
            lo,hi=height-rr*12,height+rr*12
            for _ in range(13):
                mid=(lo+hi)/2
                if np.mean(np.clip(mid+tilt,0.,hh))>height:
                    hi=mid
                else:
                    lo=mid
            center=(lo+hi)/2
            ring=np.clip(center+tilt,0.000015,hh)
            # The central optical meniscus matches the numeric bore reading.
            if up[2]>.995:
                ring=np.minimum(ring+.00042,hh)
                center=height
            start_z=v.floor_z-.00002
            end_z=v.floor_z+ring
            top_center=[0,0,v.floor_z+np.clip(center,0.000015,hh)]
        else:
            if volume<.2:
                self.visible(node,False)
                return
            # At large tilt the small remaining volume stays against the low wall.
            start_z=max(v.floor_z,v.mouth_z-.024)
            end_z=np.full(SIDES,min(v.mouth_z-.001,start_z+height))
            top_center=[0,0,float(end_z[0])]
        lower=np.c_[xy,np.full(SIDES,start_z)]
        upper=np.c_[xy,end_z]
        world=p+r.apply(np.vstack([lower,upper,top_center]))
        set_mesh(node,world)

    def stream(self,node,packet,last_tick,hz,rate):
        self.visible(node,packet is not None)
        if packet is None:
            return
        radius=float(np.clip(.00058+math.sqrt(rate)*.00029,.0006,.00235))
        step=np.linspace(0,packet.arrival,11)
        spine=np.array([packet.point(t) for t in step])
        forward=spine[-1]-spine[0]
        side=np.cross(forward,[0,1,0])
        side/=max(1e-9,np.linalg.norm(side))
        across=np.cross(side,forward)
        across/=max(1e-9,np.linalg.norm(across))
        angles=np.arange(10)*2*math.pi/10
        section=radius*(np.cos(angles)[:,None]*side+np.sin(angles)[:,None]*across)
        scale=np.linspace(1.,.77,len(spine))
        points=spine[:,None,:]+scale[:,None,None]*section
        set_mesh(node,points.reshape(-1,3))

    def powder(self,name,content,poses):
        dims,center={
            "spoon":([.014,.010,.0045],[-.070,0,.003]),
            "boat":([.020,.018,.006],[0,0,.0011]),
            "stock":([.023,.020,.0042],[0,0,.0039]),
        }[name]
        graph=self.salt[name]
        count=min(len(self.crystal_distribution),math.ceil(max(0,content.solid)*126))
        self.visible(graph,count>0)
        if count:
            points=self.crystal_distribution[:count]*dims+center
            p,r=poses[name]
            xyz=p+r.apply(points)
            graph.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz.astype(np.float32)))
            graph.GetWidthsAttr().Set([.00105]*count)

    def source_bed(self, process, poses):
        state = process.salt_stock_state(poses)
        self.visible(self.stock_bed, state["remaining_g"] > 0)
        if state["remaining_g"] <= 0:
            return
        model = process.stock
        normal = np.asarray(state["bed_plane_local_normal"])
        level = state["bed_plane_local_offset_m"]
        # Intersect the inside wall with the gravity plane from the material model.
        # Solve along each azimuth against the measured interior profile.
        lo = np.full(SIDES, model.floor)
        hi = np.full(SIDES, model.mouth)
        for _ in range(20):
            mid = (lo + hi) / 2
            radius = np.interp(mid, model.z, model.radius)
            below = (RING @ normal[:2]) * radius + mid * normal[2] < level
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        height = (lo + hi) / 2
        radius = np.interp(height, model.z, model.radius) - .00012
        upper = np.c_[RING * radius[:, None], height]
        bottom = np.c_[RING * (model.radius[0] - .00012), np.full(SIDES, model.floor + .0001)]
        local = np.vstack([bottom, upper, [0, 0, level / normal[2]]])
        p, r = poses["salt_stock"]
        set_mesh(self.stock_bed, p + r.apply(local))

    def update(self,process,poses,scale):
        now=process.tick
        self.display_scale(scale.net)
        self.source_bed(process, poses)
        for n,node in self.liquids.items():
            self.still_liquid(n,VESSELS[n],process.volume(n),now,process,*poses[n])
        for n,node in self.flow.items():
            self.stream(node,process.streams.get(n),now,process.hz,process.last_rate[n])
        for n in ("spoon","boat","stock"):
            self.powder(n,process.contents[n],poses)
        graph=self.salt["falling"]
        parcels=[q for q in process.parcels if q.amount.solid>0]
        self.visible(graph,bool(parcels))
        if parcels:
            falling=[q.point(min((now-q.start)/process.hz,q.arrival)) for q in parcels]
            graph.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.array(falling,dtype=np.float32)))
            graph.GetWidthsAttr().Set([.0017]*len(falling))
