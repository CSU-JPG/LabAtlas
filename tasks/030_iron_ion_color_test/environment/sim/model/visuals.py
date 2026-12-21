"""Menisci, free-surface sample pours and visible falling KSCN drops."""

import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .process import CUP_FLOOR, CUP_LIP, CUP_RADIUS, CUP_RIM
from .scene import CUP, DROPPER, PIPE, SAMPLES, TUBE


def _surface(stage, path, color, opacity=.80):
    material = UsdShade.Material.Define(stage,path)
    shader = UsdShade.Shader.Define(stage,path+"/Solution")
    shader.CreateIdAttr("UsdPreviewSurface")
    tint = shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f)
    tint.Set(Gf.Vec3f(*color))
    values = {"opacity":opacity, "roughness":.151,"ior":1.333,"clearcoat":.25,"clearcoatRoughness":.06}
    for k,v in values.items():
        shader.CreateInput(k,Sdf.ValueTypeNames.Float).Set(v)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface",Sdf.ValueTypeNames.Token))
    return material


def _water(stage, path, color=(.98,.995,1.), depth=0.):
    mat = _surface(stage,path,color,.28 if depth==0 else 1.)
    glass = UsdShade.Shader.Define(stage,path+"/Glass")
    glass.CreateImplementationSourceAttr("sourceAsset")
    # The measured tube layers use the native colored absorption response.
    if depth == 0.0 and stage.GetPrimAtPath("/World/LightingReview/Optics"):
        # Use the approved clear-liquid shader for the uncolored effects.
        glass.SetSourceAsset(Sdf.AssetPath("OmniSurface/OmniSurfaceBase.mdl"), "mdl")
        glass.SetSourceAssetSubIdentifier("OmniSurfaceBase", "mdl")
        shader_inputs = {
            "diffuse_reflection_weight": (Sdf.ValueTypeNames.Float, 0.0),
            "enable_specular_transmission": (Sdf.ValueTypeNames.Bool, True),
            "specular_transmission_weight": (Sdf.ValueTypeNames.Float, 1.0),
            "specular_reflection_ior": (Sdf.ValueTypeNames.Float, 1.333),
            "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.10),
            "specular_transmission_color": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color)),
            "specular_transmission_scattering_depth": (Sdf.ValueTypeNames.Float, depth),
            "emission_weight": (Sdf.ValueTypeNames.Float, 0.0),
        }
        for key, (value_type, value) in shader_inputs.items():
            glass.CreateInput(key, value_type).Set(value)
    else:
        glass.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"),"mdl")
        glass.SetSourceAssetSubIdentifier("OmniGlass","mdl")
        glass.CreateInput("glass_color",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        glass.CreateInput("glass_ior",Sdf.ValueTypeNames.Float).Set(1.333)
        glass.CreateInput("frosting_roughness",Sdf.ValueTypeNames.Float).Set(.024)
        glass.CreateInput("depth",Sdf.ValueTypeNames.Float).Set(depth)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(glass.CreateOutput("out",Sdf.ValueTypeNames.Token))
    return mat



def _tint_input(shader):
    color_input = shader.GetInput("specular_transmission_color")
    return color_input if color_input else shader.GetInput("glass_color")


def _bind_liquid(prim, fallback):
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    material, _ = binding.ComputeBoundMaterial()
    if not material or not str(material.GetPath()).startswith("/World/LightingReview/Optics/"):
        binding.Bind(fallback)


def _mesh(stage, path, material):
    mesh = UsdGeom.Mesh.Define(stage,path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _bind_liquid(mesh.GetPrim(), material)
    return mesh


def _geometry(mesh, points, faces):
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray([len(f) for f in faces]))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([i for f in faces for i in f]))
    mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(
        np.asarray([np.min(points,axis=0),np.max(points,axis=0)],dtype=np.float32)
    ))


class TubeLiquid:
    def __init__(self, stage, name, color):
        parent = "/World/VisualLiquids/"+name+"TubeLiquid"
        materials = [_water(stage,parent+f"/Depth_{i}",color,.018) for i in range(9)]
        self.mesh = _mesh(stage,TUBE[name]+"/SampleLiquid",materials[0])
        UsdShade.MaterialBindingAPI(self.mesh.GetPrim()).SetMaterialBindSubsetsFamilyType(
            UsdGeom.Tokens.partition
        )
        self.angle = np.linspace(0,math.tau,48,endpoint=False)
        self.last = None
        self.layers=[]
        for i,mat in enumerate(materials):
            subset=UsdGeom.Subset.Define(stage,self.mesh.GetPath().AppendChild(f"Depth_{i}"))
            subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
            subset.CreateFamilyNameAttr("materialBind")
            ids = list(range(1+48*i,1+48*(i+1)))
            # The first band includes the low bowl and the final band the free surface.
            if i==0:
                ids.insert(0,0)
            if i==8:
                ids.extend(range(1+48*9,1+48*10+1))
            subset.CreateIndicesAttr(Vt.IntArray(ids))
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
            mdl = UsdShade.Shader.Get(stage,mat.GetPath().AppendChild("Glass"))
            preview = UsdShade.Shader.Get(stage,mat.GetPath().AppendChild("Solution"))
            self.layers.append((_tint_input(mdl),preview.GetInput("diffuseColor")))
        UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar(
            "enableFastRefractionShadow", Sdf.ValueTypeNames.Bool
        ).Set(False)
        self.mesh.MakeInvisible()
        root=stage.GetPrimAtPath(TUBE[name]+"/Visuals")
        from pxr import Usd
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "enableFastRefractionShadow", Sdf.ValueTypeNames.Bool
                ).Set(True)

    def update(self, volume, level, container, shades):
        if volume <= .001:
            self.mesh.MakeInvisible()
            return
        stamp = (round(level,6),tuple(tuple(round(x,4) for x in c) for c in shades))
        if stamp == self.last:
            return
        self.mesh.MakeVisible()
        if self.last is None or stamp[0]!=self.last[0]:
            self.fill_geometry(level,container)
        for channels,tint in zip(self.layers,shades):
            for channel in channels:
                channel.Set(Gf.Vec3f(*tint))
        self.last = stamp

    def fill_geometry(self, level, container):
        r = container["inner_radius_m"]-.00018
        floor = container["inner_bottom_z_m"]+.00013
        shoulder = floor+r
        points=[]
        for z in np.linspace(floor+.00007,level,10):
            radius = r if z >= shoulder else math.sqrt(max(0,r*r-(shoulder-z)**2))
            points.extend((radius*math.cos(a),radius*math.sin(a),z) for a in self.angle)
        # Top ring continues to the inside of the curved meniscus.
        n = len(self.angle)
        points.extend((.72*x,.72*y,max(floor,level-.00036)) for x,y,_ in points[-n:])
        rows = len(points)//n
        faces = [list(reversed(range(n)))]
        for row in range(rows-1):
            for i in range(n):
                j=(i+1)%n
                faces.append([row*n+i,row*n+j,(row+1)*n+j,(row+1)*n+i])
        faces.append(list(range((rows-1)*n,rows*n)))
        _geometry(self.mesh,points,faces)


class CupLiquid:
    def __init__(self,stage,name,material):
        self.mesh = _mesh(stage,CUP[name]+"/SampleLiquid",material)
        self.material = material
        self.angle = np.linspace(0,math.tau,36,endpoint=False)
        self.radius = CUP_RADIUS-.00020
        self.xy = self.radius*np.column_stack((np.cos(self.angle),np.sin(self.angle)))
        self.z0 = CUP_FLOOR+.00018
        self.z1 = CUP_RIM-.00030
        self.vertices = np.vstack([np.column_stack((self.xy,np.full(len(self.xy),z))) for z in (self.z0,self.z1)])
        n=len(self.xy)
        self.faces=[list(reversed(range(n))),list(range(n,2*n))]
        self.faces.extend([i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n))

    def update(self, volume, orientation):
        if volume <= .0007:
            self.mesh.MakeInvisible()
            return
        self.mesh.MakeVisible()
        up = orientation.inv().apply([0,0,1])
        heights = np.linspace(self.z0,self.z1,48)
        span = max(1e-7, self.radius*np.linalg.norm(up[:2]))
        projected = self.vertices @ up
        lo,hi = projected.min(),projected.max()
        for _ in range(12):
            limit=(lo+hi)/2
            x=np.clip((limit-up[2]*heights)/span,-1,1)
            areas=self.radius**2*(np.arcsin(x)+math.pi/2+x*np.sqrt(1-x*x))
            amount = np.trapezoid(areas,heights)*1e6
            if amount < volume:
                lo=limit
            else:
                hi=limit
        plane=(lo+hi)/2
        polygon_points,faces,edge=[],[],[]
        for f in self.faces:
            polygon=[]
            for index,next_index in zip(f,f[1:]+f[:1]):
                a,b=self.vertices[index],self.vertices[next_index]
                da,db=projected[index]-plane,projected[next_index]-plane
                if da <= 0:
                    polygon.append(a)
                if (da <= 0) != (db <= 0):
                    point=a+(b-a)*(da/(da-db))
                    polygon.append(point)
                    edge.append(point)
            if len(polygon)>2:
                start=len(polygon_points)
                polygon_points.extend(polygon)
                faces.append(list(range(start,len(polygon_points))))
        if len(edge)>2:
            points = np.unique(np.round(np.array(edge),8),axis=0)
            c = points.mean(axis=0)
            u = points[0]-c
            u /= max(1e-10,np.linalg.norm(u))
            v = np.cross(up,u)
            indices=np.argsort(np.arctan2((points-c)@v,(points-c)@u))
            start=len(polygon_points)
            polygon_points.extend(points[indices])
            faces.append(list(range(start,len(polygon_points))))
        if polygon_points:
            _geometry(self.mesh,polygon_points,faces)


class Visuals:
    def __init__(self, stage, model):
        self.stage = stage
        UsdGeom.Scope.Define(stage,"/World/VisualLiquids")
        parent = "/World/VisualLiquids"
        self.water = _water(stage,parent+"/ClearWater")
        self.tubes,self.cups,self.streams = {},{},{}
        for name in SAMPLES:
            color = model.cfg["baseline_colors"][name]
            cup_material = _surface(stage,parent+"/"+name+"CupLiquid",color,.70)
            self.tubes[name]=TubeLiquid(stage,name,color)
            self.cups[name]=CupLiquid(stage,name,cup_material)
            curve = UsdGeom.BasisCurves.Define(stage,parent+"/"+name+"Stream")
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateWidthsAttr().Set(Vt.FloatArray([.0020]))
            UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(cup_material)
            self.streams[name]=curve
        bottle_liquid = UsdGeom.Cylinder.Define(stage,DROPPER+"/StockSolution")
        bottle_liquid.CreateRadiusAttr(.0189)
        self.bottle = bottle_liquid
        self.bottle_z = self.bottle.GetTranslateOp() or self.bottle.AddTranslateOp()
        _bind_liquid(bottle_liquid.GetPrim(), self.water)
        self.pipe = UsdGeom.Cylinder.Define(stage,PIPE+"/RetainedSolution")
        self.pipe.CreateRadiusAttr(.00169)
        self.pipe_z = self.pipe.GetTranslateOp() or self.pipe.AddTranslateOp()
        UsdShade.MaterialBindingAPI.Apply(self.pipe.GetPrim()).Bind(self.water)
        bulb = UsdGeom.Xformable(stage.GetPrimAtPath(PIPE+"/RubberBulb"))
        self.bulb_scale = bulb.GetScaleOp(opSuffix="squeeze") or bulb.AddScaleOp(opSuffix="squeeze")
        self.drops = []
        self.drop_shifts = []
        for i in range(8):
            ball = UsdGeom.Sphere.Define(stage,parent+f"/Drop_{i}")
            UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(self.water)
            self.drops.append(ball)
            self.drop_shifts.append(ball.GetTranslateOp() or ball.AddTranslateOp())

    def update(self, model, poses):
        for name in SAMPLES:
            self.tubes[name].update(sum(model.tubes[name].values()),model.level(name),
                                    model.meta["tube_profiles"][name],model.colours[name])
            p,r = poses[name+"_Cup"]
            self.cups[name].update(model.cup[name],r)
            particles=[drop.position for drop in model.parcels if drop.kind==name]
            stream=self.streams[name]
            if particles:
                if model.cup[name]>.001:
                    particles.append(p+r.apply(CUP_LIP))
                if len(particles)==1:
                    particles.append(particles[0]+[0,0,.003])
                stream.MakeVisible()
                stream.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(particles,dtype=np.float32)))
                stream.CreateCurveVertexCountsAttr().Set(Vt.IntArray([len(particles)]))
                stream.CreateExtentAttr().Set(Vt.Vec3fArray([
                    Gf.Vec3f(*map(float,np.min(particles,axis=0)-.002)),
                    Gf.Vec3f(*map(float,np.max(particles,axis=0)+.002)),
                ]))
            else:
                stream.MakeInvisible()
        h=model.bottle_level()-model.meta["bottle_m"][2]-.0032
        self.bottle.CreateHeightAttr().Set(h)
        self.bottle_z.Set(Gf.Vec3d(0,0,.0032+h/2))
        if model.pipette>.002:
            nominal_volume_ml = math.pi*.00169**2*.067*1e6
            h=.067*min(1.,model.pipette/nominal_volume_ml)
            self.pipe.MakeVisible()
            self.pipe.CreateHeightAttr().Set(h)
            self.pipe_z.Set(Gf.Vec3d(0,0,-.051+h/2))
        else:
            self.pipe.MakeInvisible()
        sx=1-model.squeeze/.017
        self.bulb_scale.Set(Gf.Vec3f(sx,1+.10*(1-sx),1))
        drops=[p for p in model.parcels if p.kind=="KSCN"]
        for idx,ball in enumerate(self.drops):
            if idx<len(drops):
                ball.MakeVisible()
                ball.CreateRadiusAttr().Set(drops[idx].radius)
                self.drop_shifts[idx].Set(Gf.Vec3d(*map(float,drops[idx].position)))
            else:
                ball.MakeInvisible()
