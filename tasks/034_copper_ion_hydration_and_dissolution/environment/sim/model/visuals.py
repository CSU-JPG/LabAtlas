"""Menisci, gravity-clipped water, salt grains, and the actual parcel stream."""

import math
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .scene import BED, CUP, GRAIN_FACES, POWDER, SAMPLES, TUBE, grain_mesh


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
    if stage.GetPrimAtPath("/World/LightingReview/Optics"):
        # Match the approved formulation while letting native chemical colors evolve.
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


def _clip_liquid(vertices, boundary, up, plane):
    """Clip a convex container mesh and close it with its gravity-facing surface."""
    points,faces,parents,edge = [],[],[],[]
    signed = vertices @ up - plane
    for face_id,face in enumerate(boundary):
        polygon = []
        for index,next_index in zip(face,face[1:]+face[:1]):
            a,b = vertices[index],vertices[next_index]
            da,db = signed[index],signed[next_index]
            if da <= 0:
                polygon.append(a)
            if (da <= 0) != (db <= 0):
                point = a+(b-a)*(da/(da-db))
                polygon.append(point)
                edge.append(point)
        if len(polygon) > 2:
            start = len(points)
            points.extend(polygon)
            faces.append(list(range(start,len(points))))
            parents.append(face_id)
    if len(edge) > 2:
        rim = np.unique(np.round(edge,8),axis=0)
        if len(rim) > 2:
            center = rim.mean(axis=0)
            axis = rim[0]-center
            axis /= np.linalg.norm(axis)
            side = np.cross(up,axis)
            order = np.argsort(np.arctan2((rim-center)@side,(rim-center)@axis))
            start = len(points)
            points.extend(rim[order])
            faces.append(list(range(start,len(points))))
            parents.append(None)
    return points,faces,parents


class TubeLiquid:
    def __init__(self, stage, name, color, profile):
        parent = "/World/VisualLiquids/"+name+"TubeLiquid"
        materials = [_water(stage,parent+f"/Depth_{i}",color,.018) for i in range(9)]
        self.mesh = _mesh(stage,TUBE[name]+"/SampleLiquid",materials[0])
        UsdShade.MaterialBindingAPI(self.mesh.GetPrim()).SetMaterialBindSubsetsFamilyType(
            UsdGeom.Tokens.partition
        )
        self.angle = np.linspace(0,math.tau,48,endpoint=False)
        self.last = None
        self.layers = []
        self.subsets = []
        self.upright_bands = []
        radius = profile["inner_radius_m"]-.00018
        floor = profile["inner_bottom_z_m"]+.00013
        bowl_angle = np.linspace(.04,math.pi/2,6)
        levels = np.concatenate((
            floor+radius*(1.-np.cos(bowl_angle)),
            np.linspace(floor+radius,profile["rim_z_m"]-.0001,6)[1:],
        ))
        radii = np.concatenate((radius*np.sin(bowl_angle),np.full(5,radius)))
        self.cavity_vertices = np.array([
            (r*math.cos(a),r*math.sin(a),z)
            for r,z in zip(radii,levels) for a in self.angle
        ])
        self.cavity_faces = self.faces(len(levels))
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
            self.upright_bands.append(ids)
            self.subsets.append(subset.CreateIndicesAttr(Vt.IntArray(ids)))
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

    def update(self, volume, surface, container, shades):
        if volume <= .001:
            self.mesh.MakeInvisible()
            return
        level,up = surface
        upright = up[2] == 1.
        geometry = (upright,round(level,6),tuple(np.round(up,4)))
        stamp = (geometry,tuple(tuple(round(x,4) for x in c) for c in shades))
        self.mesh.MakeVisible()
        if stamp == self.last:
            return
        previous = self.last[0] if self.last else None
        if geometry != previous:
            if upright:
                self.fill_geometry(level,container)
                if previous is not None and not previous[0]:
                    for subset,ids in zip(self.subsets,self.upright_bands):
                        subset.Set(Vt.IntArray(ids))
            elif not self.fill_tilted(level,up):
                self.mesh.MakeInvisible()
                return
        for channels,tint in zip(self.layers,shades):
            for channel in channels:
                channel.Set(Gf.Vec3f(*tint))
        self.last = stamp

    def fill_tilted(self, level, up):
        points,faces,parents = _clip_liquid(self.cavity_vertices,self.cavity_faces,up,level)
        if not faces:
            return False
        _geometry(self.mesh,points,faces)
        bands = [[] for _ in self.subsets]
        n = len(self.angle)
        for i,parent in enumerate(parents):
            band = 8 if parent is None else min(8,max(0,parent-1)//n)
            bands[band].append(i)
        for subset,ids in zip(self.subsets,bands):
            subset.Set(Vt.IntArray(ids))
        return True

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
        _geometry(self.mesh,points,self.faces(len(points)//n))

    def faces(self, rows):
        n = len(self.angle)
        faces = [list(reversed(range(n)))]
        for row in range(rows-1):
            for i in range(n):
                j=(i+1)%n
                faces.append([row*n+i,row*n+j,(row+1)*n+j,(row+1)*n+i])
        faces.append(list(range((rows-1)*n,rows*n)))
        return faces


class CupLiquid:
    def __init__(self,stage,name,material,profile):
        self.mesh = _mesh(stage,CUP[name]+"/SampleLiquid",material)
        self.last = None
        self.angle = np.linspace(0,math.tau,36,endpoint=False)
        self.radius = profile["radius_m"]-.00020
        self.xy = self.radius*np.column_stack((np.cos(self.angle),np.sin(self.angle)))
        self.z0 = profile["floor_m"]+.00018
        self.z1 = profile["rim_m"]-.00030
        self.vertices = np.vstack([np.column_stack((self.xy,np.full(len(self.xy),z))) for z in (self.z0,self.z1)])
        n=len(self.xy)
        self.faces=[list(reversed(range(n))),list(range(n,2*n))]
        self.faces.extend([i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n))

    def update(self, volume, orientation):
        if volume <= .0007:
            self.mesh.MakeInvisible()
            return
        up = orientation.inv().apply([0,0,1])
        stamp = (round(volume,5), tuple(np.round(up,3)))
        if stamp == self.last:
            return
        self.last = stamp
        self.mesh.MakeVisible()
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
        points,faces,_ = _clip_liquid(self.vertices,self.faces,up,plane)
        if points:
            _geometry(self.mesh,points,faces)


class GrainMesh:
    """A grain mesh in the coordinates of its support, or in world space."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.count = len(mesh.GetFaceVertexCountsAttr().Get() or ())//len(GRAIN_FACES)

    def update(self, points):
        count = len(points)
        if not count:
            self.mesh.MakeInvisible()
            return
        if count != self.count:
            faces = (GRAIN_FACES[None]+6*np.arange(count)[:,None,None]).ravel()
            self.mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray([3]*(len(GRAIN_FACES)*count)))
            self.mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray(faces.tolist()))
            self.count = count
        points = points.reshape(-1,3).astype(np.float32)
        self.mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        extent = np.array([points.min(axis=0),points.max(axis=0)],dtype=np.float32)
        self.mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
        self.mesh.MakeVisible()


class GrainVisual:
    """Draw grains at their modeled positions in a cup, in flight, or in a tube."""

    def __init__(self, stage, name, spec):
        self.stage = stage
        self.name = name
        self.color = spec["rgb"]
        self.bed_centers = np.array(spec["bed_centers_local_m"])
        self.source = GrainMesh(UsdGeom.Mesh.Get(stage,POWDER[name]))
        self.source_stamp = 0
        self.airborne = GrainMesh(grain_mesh(stage,"/World/AirborneDrySalt/"+name,self.color))
        self.beds = {name:(GrainMesh(UsdGeom.Mesh.Get(stage,BED[name])),None)}
        self.air_visible = False

    def update(self, model, air, settled):
        dry = model.dry
        flow = dry.flows[self.name]
        offsets = flow["offsets"]
        if flow["stamp"] != self.source_stamp:
            active = flow["leg"] < 2
            self.source.update(flow["p"][active,None,:]+offsets[active])
            self.source_stamp = flow["stamp"]
        moving = air+dry.spilled[self.name]
        if moving or self.air_visible:
            points = np.array([grain.p+offsets[grain.index] for grain in moving])
            self.airborne.update(points)
            self.air_visible = bool(moving)
        for receiver, grains in settled.items():
            stamp = (len(grains),model.dissolved[receiver])
            if receiver not in self.beds:
                path = TUBE[receiver]+"/DrySalt_"+self.name
                self.beds[receiver] = GrainMesh(grain_mesh(self.stage,path,self.color)),None
            bed, last = self.beds[receiver]
            if stamp == last:
                continue
            scale = (1.-stamp[1])**(1/3)
            if scale > 1.e-5:
                visible = np.zeros_like(offsets)
                visible[:len(grains)] = offsets[[g.index for g in grains]]*scale
                bed.update(self.bed_centers[:,None,:]+visible)
            else:
                bed.mesh.MakeInvisible()
            self.beds[receiver] = bed,stamp


class Visuals:
    def __init__(self, stage, model):
        root = "/World/VisualLiquids"
        UsdGeom.Scope.Define(stage,root)
        UsdGeom.Scope.Define(stage,"/World/AirborneDrySalt")
        water = _water(stage,root+"/ClearWater",(1.,1.,1.))
        self.tubes, self.cups, self.streams, self.salts = {},{},{},{}
        for name in SAMPLES:
            profile = model.meta["tube_profiles"][name]
            self.tubes[name] = TubeLiquid(stage,name,(1.,1.,1.),profile)
            self.cups[name] = CupLiquid(stage,name,water,model.meta["cup_profile"])
            stream = UsdGeom.BasisCurves.Define(stage,root+"/"+name+"Jet")
            stream.CreateTypeAttr(UsdGeom.Tokens.linear)
            stream.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            stream.CreateWidthsAttr().Set([2.*model.stream_radius])
            UsdShade.MaterialBindingAPI.Apply(stream.GetPrim()).Bind(water)
            self.streams[name] = stream
            self.salts[name] = GrainVisual(stage,name,model.meta["dry_solids"][name])

    def update(self, model, cups):
        air = {n:[] for n in SAMPLES}
        settled = {n:{} for n in SAMPLES}
        for grain in model.dry.air:
            air[grain.source].append(grain)
        for receiver, grains in model.dry.captured.items():
            for grain in grains:
                settled[grain.source].setdefault(receiver,[]).append(grain)
        for name in SAMPLES:
            volume = model.volume(name)
            profile = model.meta["tube_profiles"][name]
            color = np.array(model.colour(name))
            # Keep the free surface and tube core in a common hue while
            # softening the optical contrast in the highest band.
            tint = [tuple(1.-weight*(1.-color)) for weight in np.linspace(1,.86,9)]
            self.tubes[name].update(volume,model.tube_surfaces[name],profile,tint)
            cup, rotation = cups[name]
            self.cups[name].update(model.remaining[name]+model.buffer[name],rotation)
            self.salts[name].update(model,air[name],settled[name])
            particles = [p.p for p in model.parcels if p.source == name]
            stream = self.streams[name]
            if not particles:
                stream.MakeInvisible()
                continue
            if model.remaining[name] > .001:
                particles.append(cup+rotation.apply(model.lip))
            elif len(particles) == 1:
                particles.append(particles[0]+[0,0,.0025])
            points = np.asarray(particles,dtype=np.float32)
            stream.MakeVisible()
            stream.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            stream.CreateCurveVertexCountsAttr().Set([len(points)])
            extent = np.array([points.min(axis=0)-.002,points.max(axis=0)+.002],dtype=np.float32)
            stream.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent))
