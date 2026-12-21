"""Render the same conserved process read by the independent acceptance checks."""
import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

PATH="/World/Experiment"

def vec(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a,dtype=np.float32))

def material(stage,name,ior=None):
    path=PATH+"/Looks/"+name
    mat=UsdShade.Material.Define(stage,path)
    preview=UsdShade.Shader.Define(stage,path+"/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.98,.98,.98))
    preview.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.12 if ior is None else .025)
    if ior is not None:
        preview.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(.38)
        preview.CreateInput("ior",Sdf.ValueTypeNames.Float).Set(ior)
        shader=UsdShade.Shader.Define(stage,path+"/OmniGlass")
        shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"),"mdl")
        shader.SetSourceAssetSubIdentifier("OmniGlass","mdl")
        shader.CreateInput("glass_ior",Sdf.ValueTypeNames.Float).Set(ior)
        shader.CreateInput("frosting_roughness",Sdf.ValueTypeNames.Float).Set(.022)
        shader.CreateInput("thin_walled",Sdf.ValueTypeNames.Bool).Set(False)
        shader.CreateInput("glass_color",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1,1,1))
        shader.CreateOutput("out",Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(),"out")
    mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),"surface")
    return mat


def water_material(stage,path, *, absorption_depth=.05, roughness=.05):
    material=UsdShade.Material.Define(stage,path)
    preview=UsdShade.Shader.Define(stage,path+'/Shader')
    preview.CreateIdAttr('UsdPreviewSurface')
    for name,kind,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(1,1,1)),('opacity',Sdf.ValueTypeNames.Float,.18),('roughness',Sdf.ValueTypeNames.Float,.05),('ior',Sdf.ValueTypeNames.Float,1.333)]:
        preview.CreateInput(name,kind).Set(value)
    preview.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),'surface')
    shader=UsdShade.Shader.Define(stage,path+'/WaterMdl')
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath('OmniSurface/OmniSurfaceBase.mdl'),'mdl')
    shader.SetSourceAssetSubIdentifier('OmniSurfaceBase','mdl')
    inputs=[('diffuse_reflection_weight',Sdf.ValueTypeNames.Float,0.),
        ('enable_specular_transmission',Sdf.ValueTypeNames.Bool,True),
        ('specular_transmission_weight',Sdf.ValueTypeNames.Float,1.),
        ('specular_reflection_ior',Sdf.ValueTypeNames.Float,1.333),
        ('specular_reflection_roughness',Sdf.ValueTypeNames.Float,roughness),
        ('specular_transmission_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(1,1,1)),
        ('specular_transmission_scattering_depth',Sdf.ValueTypeNames.Float,absorption_depth),
        ('emission_weight',Sdf.ValueTypeNames.Float,0.)]
    for name,kind,value in inputs:shader.CreateInput(name,kind).Set(value)
    shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    return material

def upright_liquid_mesh(profile, height):
    """Build a closed, smoothed visual surface within the calibrated upright cavity."""
    profile = np.asarray(profile, dtype=float)
    segments = 128
    depth = height - profile[0, 0]
    bottom = profile[0, 0] + min(0.0004, 0.1 * depth)
    rim = min(0.00055, 0.32 * (height - bottom))
    shoulder = height - rim
    heights = np.r_[bottom, profile[(profile[:, 0] > bottom) & (profile[:, 0] < shoulder), 0], shoulder]
    radii = np.interp(heights, profile[:, 0], profile[:, 1])
    radii -= np.minimum(0.00055, 0.05 * radii)
    # The side uses the cavity profile. Match it to a rounded lip with a
    # horizontal tangent at the unmodified free-surface plane.
    slopes = np.gradient(radii, heights)
    angle = np.linspace(0.0, np.pi / 2, 7)
    lip_radius = min(rim, 0.2 * radii[-1])
    lip_heights = shoulder + rim * np.sin(angle)
    lip_radii = radii[-1] - lip_radius * (1.0 - np.cos(angle))
    ring_heights = np.r_[heights[:-1], lip_heights]
    ring_radii = np.r_[radii[:-1], lip_radii]
    radial_normals = np.r_[np.ones(len(heights) - 1), rim * np.cos(angle)]
    vertical_normals = np.r_[-slopes[:-1], lip_radius * np.sin(angle)]

    theta = np.arange(segments) * (2.0 * np.pi / segments)
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    points = np.empty((len(ring_heights), segments, 3))
    points[..., :2] = ring_radii[:, None, None] * directions
    points[..., 2] = ring_heights[:, None]
    normals = np.empty_like(points)
    normals[..., :2] = radial_normals[:, None, None] * directions
    normals[..., 2] = vertical_normals[:, None]
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    normals = normals.reshape(-1, 3)

    current = np.arange((len(ring_heights) - 1) * segments).reshape(-1, segments)
    following = np.roll(current, -1, axis=1)
    quads = np.stack((current, following, following + segments, current + segments), axis=-1).reshape(-1, 4)
    top = np.arange(len(ring_heights) * segments - segments, len(ring_heights) * segments)
    floor = np.arange(segments - 1, -1, -1)
    counts = np.r_[np.full(len(quads), 4), segments, segments]
    indices = np.r_[quads.ravel(), top, floor]
    corner_normals = np.vstack((
        normals[quads.ravel()],
        np.tile((0.0, 0.0, 1.0), (segments, 1)),
        np.tile((0.0, 0.0, -1.0), (segments, 1)),
    ))
    return points.reshape(-1, 3), counts, indices, corner_normals
def fast_shadow(prim):
    pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "enableFastRefractionShadow", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant,
    )
    pv.Set(True)
    assert pv.Get() is True


def bind_vessel_optics(runtime, visuals):
    stage = runtime.stage
    spec = {
        "beaker": ("SM_PYREX_1000_100_Glass_Mesh", .008, .06, .0016, .021),
        "rinse": ("SM_PYREX_1000_100_Glass_Mesh", .008, .06, .0016, .021),
        "makeup": ("SM_PYREX_1000_100_Glass_Mesh", .008, .06, .0016, .021),
        "flask": ("SM_FlaskGlass_Mesh", .025, .16, .0014, .0135),
        "funnel": ("SM_GLASS_FUNNEL_60DEG_SHORT_STEM_Glass_Mesh", .025, None, None, None),
    }
    water = {
        "beaker": water_material(stage,"/World/Experiment/Looks/RT2BeakerWater",roughness=.14,absorption_depth=.05),
        "flask": water_material(stage,"/World/Experiment/Looks/RT2FlaskWater",roughness=.10,absorption_depth=0.),
    }
    cache = UsdGeom.XformCache()
    for name, (key, wall_rough, foot_rough, foot_top, foot_radius) in spec.items():
        if name not in runtime.meta["objects"]:
            continue
        body = stage.GetPrimAtPath(runtime.meta["objects"][name]["path"])
        glass = next(p for p in Usd.PrimRange(body) if p.GetName() == key)
        if name in {"beaker", "rinse", "makeup"} and glass.GetChild("FootOptics"):
            edge = glass.GetChild("FootOptics")
            for prim, roughness in ((glass, .025), (edge, .16)):
                bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                readback = UsdShade.Shader(bound.GetPrim().GetChild("Shader")).GetInput("frosting_roughness").Get()
                assert np.isclose(readback, roughness)
            fast_shadow(glass)
            liquid = visuals.vessels[name][0]
            UsdShade.MaterialBindingAPI.Apply(liquid.GetPrim()).Bind(water["beaker"])
            fast_shadow(liquid.GetPrim())
            continue
        solid = material(stage, "RT2" + name + "Wall", 1.474)
        wall = UsdShade.Shader.Get(stage, str(solid.GetPath()) + "/OmniGlass")
        wall.GetInput("frosting_roughness").Set(wall_rough)
        UsdShade.MaterialBindingAPI.Apply(glass).Bind(solid)
        fast_shadow(glass)
        main_subset = stage.GetPrimAtPath(glass.GetPath().AppendChild("M_Borosilicate"))
        if main_subset:
            UsdShade.MaterialBindingAPI.Apply(main_subset).Bind(solid)
        if foot_rough is not None:
            mesh = UsdGeom.Mesh(glass)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            transform = np.array(cache.GetLocalToWorldTransform(glass) *
                                 cache.GetLocalToWorldTransform(body).GetInverse())
            local = (np.c_[points, np.ones(len(points))] @ transform)[:, :3]
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            radial = np.linalg.norm(local[:, :2], axis=1)
            foot = np.flatnonzero(
                (np.maximum.reduceat(local[indices, 2], starts) <= foot_top) &
                (np.minimum.reduceat(radial[indices], starts) >= foot_radius)
            )
            assert len(foot) > 0
            if main_subset:
                subset = UsdGeom.Subset(main_subset)
                original = np.asarray(subset.GetIndicesAttr().Get(), dtype=int)
                assert np.isin(foot,original).all()
                subset.GetIndicesAttr().Set(np.setdiff1d(original,foot).tolist())
            edge = UsdShade.MaterialBindingAPI.Apply(glass).CreateMaterialBindSubset("FootOptics", foot.tolist())
            finish = material(stage, "RT2" + name + "Foot", 1.474)
            UsdShade.Shader.Get(stage, str(finish.GetPath()) + "/OmniGlass").GetInput(
                "frosting_roughness").Set(foot_rough)
            UsdShade.MaterialBindingAPI.Apply(edge.GetPrim()).Bind(finish)
        liquid = visuals.vessels[name][0]
        UsdShade.MaterialBindingAPI.Apply(liquid.GetPrim()).Bind(water["flask" if name == "flask" else "beaker"])
        fast_shadow(liquid.GetPrim())


def shell(profile,segments=56):
    # The two horizontal cap disks complete the liquid-volume boundary.
    t=np.linspace(0,math.tau,segments,endpoint=False)
    angle=np.c_[np.cos(t),np.sin(t)]
    z,r=profile.T
    v=np.c_[(np.maximum(.00001,r-.00009)[:,None,None]*angle).reshape(-1,2),
            np.repeat(z,segments)]
    faces=[]
    for k in range(len(profile)-1):
        for i in range(segments):
            j=(i+1)%segments
            faces.append(np.array([k*segments+i,k*segments+j,(k+1)*segments+j,(k+1)*segments+i]))
    faces.extend((np.arange(segments-1,-1,-1),len(v)-segments+np.arange(segments)))
    return v,faces

def clip(v,faces,up,h,wetting=.00032):
    # Build a flat free surface at the gravity plane with a narrow concave meniscus.
    value=v@up-h
    points=[]
    polygons=[]
    edge=[]
    for face in faces:
        above=value[face]>0
        if above.all():
            continue
        if not above.any():
            indices=np.arange(len(points),len(points)+len(face))
            points.extend(v[face])
            polygons.append(indices)
            continue
        subgroup=[]
        for a,b in zip(face,np.roll(face,-1)):
            if value[a]<=0:
                subgroup.append(v[a])
            if (value[a]<=0)!=(value[b]<=0):
                pt=v[a]+(v[b]-v[a])*(-value[a])/(value[b]-value[a])
                subgroup.append(pt)
                edge.append(pt)
        if len(subgroup)>2:
            polygons.append(np.arange(len(points),len(points)+len(subgroup)))
            points.extend(subgroup)
    if len(edge)>3:
        boundary=np.unique(np.round(edge,8),axis=0)
        at=boundary.mean(axis=0)
        axis=np.cross(up,[1,0,0])
        if np.linalg.norm(axis)<.1:
            axis=np.cross(up,[0,1,0])
        axis/=np.linalg.norm(axis)
        orth=np.cross(up,axis)
        delta=boundary-at
        order=np.argsort(np.arctan2(delta@orth,delta@axis))
        boundary=boundary[order]
        n=len(boundary)
        k=len(points)
        points.extend(boundary)
        points.extend(at+(boundary-at)*.92-up*wetting)
        points.append(at-up*wetting)
        for i in range(n):
            j=(i+1)%n
            polygons.append([k+i,k+j,k+n+j,k+n+i])
            polygons.append([k+n+i,k+n+j,k+2*n])
    return np.asarray(points),polygons

class Visuals:
    def __init__(self,runtime,solution):
        self.r=runtime
        self.solution=solution
        self.stage=runtime.stage
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        water=material(self.stage,"ClearWater",1.333)
        salt=material(self.stage,"Salt")
        self.vessels={}
        for name,v in solution.vessels.items():
            mesh=UsdGeom.Mesh.Define(self.stage,PATH+"/Water/"+name)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateNormalsAttr()
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            mesh.GetPrim().CreateAttribute("primvars:enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(False)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(water)
            # Bound the image cost while preserving dense neck samples where the level is read.
            profile=v.profile[::3]
            if profile[-1,0]!=v.profile[-1,0]:
                profile=np.r_[profile,[v.profile[-1]]]
            self.vessels[name]=mesh,shell(profile)
        bind_vessel_optics(runtime,self)
        self.jet=UsdGeom.BasisCurves.Define(self.stage,PATH+"/Water/Jet")
        self.jet.CreateTypeAttr("linear")
        self.jet.CreateCurveVertexCountsAttr([12])
        self.jet.CreatePointsAttr(vec(np.zeros((12,3))))
        self.jet.MakeInvisible()
        self.jet.SetWidthsInterpolation("constant")
        self.jet.CreateWidthsAttr([.0016])
        UsdShade.MaterialBindingAPI.Apply(self.jet.GetPrim()).Bind(water)
        self.drop=UsdGeom.Sphere.Define(self.stage,PATH+"/Water/FallingDrop")
        self.drop_transform=UsdGeom.Xformable(self.drop).AddTranslateOp()
        UsdShade.MaterialBindingAPI.Apply(self.drop.GetPrim()).Bind(water)
        self.drop.MakeInvisible()
        self.grain=UsdGeom.Points.Define(self.stage,PATH+"/SaltBed")
        UsdShade.MaterialBindingAPI.Apply(self.grain.GetPrim()).Bind(salt)
        rng=np.random.default_rng(runtime.config["randomization"]["seed"])
        ang=rng.uniform(0,math.tau,750)
        rad=rng.beta(1.8,3.9,len(ang))*.021
        self.bed=np.c_[rad*np.cos(ang),rad*np.sin(ang),.0033+rng.uniform(0,.002,len(ang))*(1-rad/.022)]

    def update(self):
        for name,(mesh,(v,f)) in self.vessels.items():
            volume=self.solution.water[name]
            if volume<.003:
                mesh.MakeInvisible()
                continue
            p,r=self.r.pose(name)
            up=r.inv().apply([0,0,1])
            # Integrate partial neck sections before drawing the moving capillary surface.
            h=self.solution.vessels[name].plane(up,volume,integrate_section=(name=="flask"))
            profile=self.solution.vessels[name].profile
            if name in {"beaker","rinse","makeup","flask"} and up[2]>.9999 and h>profile[0,0]:
                points,counts,indices,normals=upright_liquid_mesh(profile,h)
            else:
                points,faces=clip(v,f,up,h)
                if len(faces)<2:
                    mesh.MakeInvisible()
                    continue
                counts=np.asarray([len(face) for face in faces])
                indices=np.concatenate(faces)
                ends=np.cumsum(counts)
                starts=ends-counts
                corners=points[indices]
                following=np.roll(corners,-1,axis=0)
                following[ends-1]=corners[starts]
                face_normals=np.add.reduceat(np.cross(corners,following),starts,axis=0)
                lengths=np.linalg.norm(face_normals,axis=1)
                face_normals[lengths<1e-12]=up
                face_normals/=np.linalg.norm(face_normals,axis=1)[:,None]
                normals=np.repeat(face_normals,counts,axis=0)
            points=r.apply(points)+p
            with Sdf.ChangeBlock():
                mesh.GetPointsAttr().Set(vec(points))
                mesh.GetExtentAttr().Set(vec([points.min(axis=0),points.max(axis=0)]))
                mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
                mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
                mesh.GetNormalsAttr().Set(vec(r.apply(normals)))
            mesh.MakeVisible()
        if self.solution.stream:
            a,b,rate=self.solution.stream
            t=np.linspace(0,1,12)
            points=a+(b-a)*t[:,None]
            points[:,2]+=.005*t*(1-t)
            self.jet.GetPointsAttr().Set(vec(points))
            self.jet.GetWidthsAttr().Set([min(.002,.0004+rate*.00006)])
            self.jet.MakeVisible()
        else:
            self.jet.MakeInvisible()
        drop=self.solution.active_drop
        if drop is None:
            self.drop.MakeInvisible()
        else:
            age=self.r.steps*self.r.dt-drop["released_s"]
            point=drop["position"]-[0,0,.5*9.81*age**2]
            radius=(drop["amount_ml"]*1e-6*3/(4*math.pi))**(1/3)
            self.drop.GetRadiusAttr().Set(radius)
            self.drop_transform.Set(Gf.Vec3d(*point))
            self.drop.MakeVisible()
        count=math.ceil(len(self.bed)*self.solution.undissolved/self.solution.cfg["salt_g"])
        if count:
            p,r=self.r.pose("beaker")
            self.grain.MakeVisible()
            self.grain.GetPointsAttr().Set(vec(r.apply(self.bed[:count])+p))
            self.grain.GetWidthsAttr().Set([.00055]*count)
        else:
            self.grain.MakeInvisible()
