"""Closed liquid surfaces, ballistic drops and conservative concentration fronts in actual world scale.

These visuals follow the reduced transport model. Free surfaces use gravity and
measured cup acceleration; they are not a full Navier--Stokes/optical calibration.
"""
import math
from functools import lru_cache
import numpy as np
from pxr import Gf, Sdf, Vt, UsdGeom, UsdShade
from .reaction_transport import DEFAULTS

ROOT = "/World/Experiment/Liquids"
CUPS = ("starch_cup", "water_cup")
TOOLS = ("starch_sampler", "water_sampler", "iodine")

def vectors(a):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, dtype=np.float32))

def glass(stage, path, colour, roughness=.025):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+"/Glass")
    shader.CreateImplementationSourceAttr().Set("sourceAsset")
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    for key,value in (("glass_ior",1.333),("frosting_roughness",roughness)):
        shader.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
    shader.CreateInput("thin_walled",Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("glass_color",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateOutput("out",Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(),"out")
    fallback = UsdShade.Shader.Define(stage,path+"/Preview")
    fallback.CreateIdAttr("UsdPreviewSurface")
    fallback.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    fallback.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(roughness)
    fallback.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(.3)
    fallback.CreateInput("ior",Sdf.ValueTypeNames.Float).Set(1.333)
    mat.CreateSurfaceOutput().ConnectToSource(fallback.ConnectableAPI(),"surface")
    return mat

def pigment(stage,path,colour,opacity=.25):
    mat=UsdShade.Material.Define(stage,path)
    # Required by Kit's opacity-override material classification. Otherwise a
    # valid PreviewSurface.opacity may still be treated as an opaque surface.
    # https://docs.omniverse.nvidia.com/dev-guide/latest/release-notes/107_3.html
    mat.GetPrim().CreateAttribute("omni:rtx:enableCutoutOpacity",Sdf.ValueTypeNames.Bool).Set(True)
    s=UsdShade.Shader.Define(stage,path+"/Surface");s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    s.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(1.)
    s.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(float(opacity))
    s.CreateInput("useSpecularWorkflow",Sdf.ValueTypeNames.Int).Set(1)
    s.CreateInput("specularColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.))
    s.CreateInput("ior",Sdf.ValueTypeNames.Float).Set(1.)
    mat.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),"surface")
    mdl=UsdShade.Shader.Define(stage,path+"/Pigment")
    mdl.CreateImplementationSourceAttr().Set("sourceAsset")
    mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"),"mdl")
    mdl.SetSourceAssetSubIdentifier("OmniPBR","mdl")
    mdl.CreateInput("diffuse_color_constant",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    for key,value in (("reflection_roughness_constant",1.),("metallic_constant",0.),
                      ("specular_level",0.),("opacity_constant",float(opacity)),("opacity_threshold",0.)):
        mdl.CreateInput(key,Sdf.ValueTypeNames.Float).Set(value)
    mdl.CreateInput("enable_opacity",Sdf.ValueTypeNames.Bool).Set(True)
    mdl.CreateOutput("out",Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(mdl.ConnectableAPI(),"out")
    return mat

@lru_cache(maxsize=4)
def topology(n=96):
    # Bottom disk, cylindrical skirt, then concentric top rings and centre.
    radii=[1.,.97,.90,.75,.50,.25]
    theta=np.arange(n)*2*math.pi/n
    xy=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    rings=[np.c_[xy,np.zeros(n)]]
    rings += [np.c_[xy*r,np.ones(n)] for r in radii]
    points=np.vstack([[0,0,0],*rings,[0,0,1]])
    faces=[]
    for k in range(n):
        nxt=(k+1)%n
        faces.append([0,1+nxt,1+k])
        for j in range(len(rings)-1):
            a=1+j*n+k;b=1+j*n+nxt;c=b+n;d=a+n
            faces += [[a,b,c],[a,c,d]]
        last=1+(len(rings)-1)*n
        faces.append([last+k,last+nxt,len(points)-1])
    return points,np.asarray(faces,dtype=np.int32)

def mesh(stage,path,material):
    m=UsdGeom.Mesh.Define(stage,path)
    p,f=topology()
    m.CreatePointsAttr().Set(vectors(p*.001))
    m.CreateFaceVertexCountsAttr().Set([3]*len(f))
    m.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()))
    m.CreateSubdivisionSchemeAttr().Set("none")
    m.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
    return m

def curves(stage,path,material):
    c=UsdGeom.BasisCurves.Define(stage,path)
    c.CreateTypeAttr().Set("linear");c.CreateWrapAttr().Set("nonperiodic")
    c.CreateCurveVertexCountsAttr().Set([2])
    c.CreatePointsAttr().Set([(0,0,0),(0,0,.0001)])
    c.CreateWidthsAttr().Set([.00001,.00001]);c.SetWidthsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(material)
    c.CreateVisibilityAttr().Set("invisible")
    return c

def create_visuals(stage,meta):
    stage.DefinePrim(ROOT,"Xform")
    info={"cups":{},"sources":{},"streams":{},"pendants":{}}
    optics={**DEFAULTS,**meta["experiment"].get("reaction_transport",{})}
    for name in CUPS:
        path=ROOT+"/"+name
        mat=glass(stage,path+"Material",[.97,.98,.965] if name=="starch_cup" else [.985,.995,1.],.075 if name=="starch_cup" else .022)
        mesh(stage,path,mat)
        dye=pigment(stage,path+"Dye",optics["plume_blue_rgb"] if name=="starch_cup" else optics["uniform_amber_rgb"])
        mesh(stage,path+"PlumeMesh",dye).GetVisibilityAttr().Set("invisible")
        info["cups"][name]={"mesh":path,"material":path+"Material","plume_mesh":path+"PlumeMesh"}
    for name in TOOLS:
        colour=[.97,.98,.965] if name=="starch_sampler" else [.985,.995,1.] if name=="water_sampler" else [.47,.17,.012]
        path=ROOT+"/"+name
        mat=glass(stage,path+"Material",colour,.06 if name=="starch_sampler" else .022)
        mesh(stage,path+"Contents",mat)
        curves(stage,path+"Stream",mat)
        info["sources"][name]={"mesh":path+"Contents","material":path+"Material"}
        info["streams"][name]=path+"Stream"
        if name!="iodine":
            pendant=UsdGeom.PointInstancer.Define(stage,path+"TipDrop")
            stage.DefinePrim(path+"TipDrop/Prototypes","Scope")
            proto=UsdGeom.Sphere.Define(stage,path+"TipDrop/Prototypes/Sphere")
            proto.CreateRadiusAttr().Set(1.)
            UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(mat)
            pendant.CreatePrototypesRel().SetTargets([proto.GetPath()])
            pendant.CreateProtoIndicesAttr().Set([])
            pendant.CreatePositionsAttr().Set([]);pendant.CreateScalesAttr().Set([])
            info["pendants"][name]=str(pendant.GetPath())
    mat=glass(stage,ROOT+"/IodineDropMaterial",[.43,.13,.009],.018)
    drops=UsdGeom.PointInstancer.Define(stage,ROOT+"/Drops")
    stage.DefinePrim(ROOT+"/Drops/Prototypes","Scope")
    sphere=UsdGeom.Sphere.Define(stage,ROOT+"/Drops/Prototypes/Sphere")
    sphere.CreateRadiusAttr().Set(1.);sphere.CreatePurposeAttr().Set("render")
    UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(mat)
    drops.CreatePrototypesRel().SetTargets([sphere.GetPath()])
    drops.CreateProtoIndicesAttr().Set([]);drops.CreatePositionsAttr().Set([])
    drops.CreateScalesAttr().Set([])
    info["drops"]=str(drops.GetPath())
    meta["liquid_visuals"]=info
    meta["process_model"]={"transport":"piston-displacement metering, calibrated full pump strokes, ballistic flight and geometric cup capture",
        "free_surface":"closed volume-preserving meniscus mesh, gravity-aligned with damped acceleration response and impact ripples",
        "reaction":"conservative cylindrical free/complexed iodine finite-volume transport, source-composition binding; estimated molecular/binding coefficients plus explicit impact/motion eddy convection assumptions, not calibrated kinetics or CFD",
        "reaction_optics":"single non-refractive concentration-isosurface pigment mesh inside one liquid shell; plume diffuse display colour is distinct from uniform shell transmittance, smooth display front and lower-decile background tint, not optical volume integration",
        "reaction_transport_parameters":dict(DEFAULTS,**meta["experiment"].get("reaction_transport",{})),
        "finite_volume_reference":"https://github.com/usnistgov/fipy",
        "scored_colour":False,
        "sampler_tip_retention":"water-like surface tension 0.072N/m; conservative 0.5 Tate-force scale on 1mm bore radius, jet release at Weber>=1; engineering approximation, not measured nozzle calibration",
        "surface_tension_reference":"https://iapws.org/technical-guidance/release/Surf-H2O",
        "drop_force_reference":"https://nvlpubs.nist.gov/nistpubs/ScientificPapers/nbsscientificpaper540vol21p563_A2b.pdf"}


def set_colour(stage,path,colour):
    for child,key in (("Glass","glass_color"),("Preview","diffuseColor")):
        UsdShade.Shader(stage.GetPrimAtPath(path+"/"+child)).GetInput(key).Set(Gf.Vec3f(*map(float,colour)))

def update_liquid(stage,path,p,r,volume_ml,radius,floor,normal_local=None,ripple=None,time_s=0.,meniscus_m=.00038):
    m=UsdGeom.Mesh(stage.GetPrimAtPath(path))
    if volume_ml<1e-5:
        m.GetVisibilityAttr().Set("invisible");return
    m.GetVisibilityAttr().Set("inherited")
    template,faces=topology();points=template.copy()
    points[:,:2]*=radius
    # Polygon area, rather than pi*r*r, matches the rendered closed polyhedron.
    n=96;area=.5*n*radius**2*math.sin(2*math.pi/n)
    height=volume_ml*1e-6/area
    top=template[:,2]>.5
    points[:,2]=floor
    x,y=points[top,:2].T
    radial=np.hypot(x,y)/radius
    normal=np.array([0.,0.,1.]) if normal_local is None else np.asarray(normal_local)
    slope=-(normal[0]*x+normal[1]*y)/max(.6,float(normal[2]))
    # Short wetting meniscus. Suppress it for the first very thin film.
    surface=meniscus_m*np.exp(-(1-radial)/.040)*min(1.,height/.0015)
    wave=np.zeros(len(x))
    if ripple is not None:
        for event in ripple[-8:]:
            age=time_s-event["time_s"]
            if 0<=age<1.5:
                distance=np.hypot(x-event["xy"][0],y-event["xy"][1])
                wave += .00016*np.sin(1800*distance-40*age)*np.exp(-4*age-distance/.018)
    points[top,2]=floor+height+slope+surface+wave
    # Correct the exact signed tetrahedral volume; this is linear in top height.
    def signed(v):
        return np.einsum("ij,ij->i",v[faces[:,0]],np.cross(v[faces[:,1]],v[faces[:,2]])).sum()/6.
    points[top,2]+=(volume_ml*1e-6-signed(points))/area
    # The allowed cup tilt and acceleration keep the free surface above the floor.
    if points[top,2].min()<floor+.00001:
        points[top,2]=np.maximum(points[top,2],floor+.00001)
        points[top,2]+=(volume_ml*1e-6-signed(points))/area
    world=r.apply(points)+p
    cross=np.cross(world[faces[:,1]]-world[faces[:,0]],world[faces[:,2]]-world[faces[:,0]])
    normals=np.zeros_like(world)
    for col in range(3):np.add.at(normals,faces[:,col],cross)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    m.GetPointsAttr().Set(vectors(world));m.CreateNormalsAttr().Set(vectors(normals))

def update_curves(stage,path,lines,widths):
    c=UsdGeom.BasisCurves(stage.GetPrimAtPath(path))
    lines=[np.asarray(line,float) for line in lines if len(line)>=2]
    if not lines:
        c.GetVisibilityAttr().Set("invisible");return
    c.GetVisibilityAttr().Set("inherited")
    c.GetCurveVertexCountsAttr().Set([len(line) for line in lines])
    c.GetPointsAttr().Set(vectors(np.vstack(lines)))
    if np.isscalar(widths):
        w=np.full(sum(map(len,lines)),float(widths))
    else:w=np.concatenate(widths)
    c.GetWidthsAttr().Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(w,dtype=np.float32)))

def update_drops(stage,path,positions,volumes_ml,velocities):
    inst=UsdGeom.PointInstancer(stage.GetPrimAtPath(path))
    count=len(positions)
    inst.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(count,dtype=np.int32)))
    inst.GetPositionsAttr().Set(vectors(np.asarray(positions).reshape(-1,3)))
    radii=np.cbrt(np.asarray(volumes_ml)*1e-6*3/(4*math.pi))
    scales=np.repeat(radii[:,None],3,axis=1)
    if count:
        # Mild fall elongation with conserved volume, no oversized decorative drops.
        stretch=1+np.minimum(.30,np.linalg.norm(velocities,axis=1)*.25)
        scales[:,:2]/=np.sqrt(stretch[:,None]);scales[:,2]*=stretch
    inst.GetScalesAttr().Set(vectors(scales))


@lru_cache(maxsize=2)
def plume_lattice(nxy=36,nz=16):
    """Display sampling only; these nodes do not hold or evolve any material."""
    xyz=np.stack(np.meshgrid(np.linspace(-1,1,nxy),np.linspace(-1,1,nxy),np.linspace(0,1,nz),indexing="ij"),axis=-1)
    index=np.arange(nxy*nxy*nz).reshape(nxy,nxy,nz)
    cubes=np.stack([index[:-1,:-1,:-1],index[1:,:-1,:-1],index[1:,1:,:-1],index[:-1,1:,:-1],
                    index[:-1,:-1,1:],index[1:,:-1,1:],index[1:,1:,1:],index[:-1,1:,1:]],axis=-1).reshape(-1,8)
    pattern=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    return xyz,cubes[:,pattern].reshape(-1,4)

def isosurface(points,values,tetrahedra,level):
    """Marching tetrahedra; linear edge crossings and smooth field normals."""
    scalars=values.reshape(-1);p=points.reshape(-1,3)
    v=scalars[tetrahedra];inside=v>level;count=inside.sum(axis=1)
    active=(count>0)&(count<4)
    t=tetrahedra[active];v=v[active];inside=inside[active];count=count[active]
    if not len(t):return np.empty((0,3)),np.empty((0,3),dtype=np.int32)
    tris=[]
    # Sort vertices by inside/outside status. The 2/2 case is a quadrilateral.
    order=np.argsort(~inside,axis=1,kind="stable")
    t=np.take_along_axis(t,order,axis=1);v=np.take_along_axis(v,order,axis=1)
    def edge(tt,vv,a,b):
        alpha=(level-vv[:,a])/(vv[:,b]-vv[:,a])
        return p[tt[:,a]]+alpha[:,None]*(p[tt[:,b]]-p[tt[:,a]])
    for n in (1,2,3):
        tt=t[count==n];vv=v[count==n]
        if not len(tt):continue
        if n==1:tri=np.stack([edge(tt,vv,0,1),edge(tt,vv,0,2),edge(tt,vv,0,3)],axis=1)
        elif n==3:tri=np.stack([edge(tt,vv,3,0),edge(tt,vv,3,2),edge(tt,vv,3,1)],axis=1)
        else:
            ac=edge(tt,vv,0,2);ad=edge(tt,vv,0,3);bc=edge(tt,vv,1,2);bd=edge(tt,vv,1,3)
            tri=np.concatenate([np.stack([ac,ad,bd],axis=1),np.stack([ac,bd,bc],axis=1)])
        tris.append(tri)
    raw=np.concatenate(tris).reshape(-1,3)
    vertices,inverse=np.unique(np.round(raw,10),axis=0,return_inverse=True)
    return vertices,inverse.reshape(-1,3).astype(np.int32)

def update_concentration(stage,entry,field,p,r,initial_colour):
    """A smooth, non-refractive pigment boundary inside the one liquid shell.

    This inexpensive graphics approximation displays the computed concentration
    front, not optical volume ray integration. Opacity / absorption sensitivity
    are display parameters; neither changes physical moles or transport.
    """
    from scipy.ndimage import gaussian_filter,map_coordinates
    path=entry.get("plume_mesh",entry["mesh"]+"PlumeMesh")
    matpath=entry["mesh"]+"Dye"
    if not stage.GetPrimAtPath(matpath+"/Pigment"):
        pigment(stage,matpath,field.p["plume_blue_rgb"],.0)
    if not stage.GetPrimAtPath(path):
        material=UsdShade.Material(stage.GetPrimAtPath(matpath))
        mesh(stage,path,material).GetVisibilityAttr().Set("invisible")
    old=stage.GetPrimAtPath(entry["plumes"]) if entry.get("plumes") else None
    if old:UsdGeom.Imageable(old).GetVisibilityAttr().Set("invisible")
    m=UsdGeom.Mesh(stage.GetPrimAtPath(path))
    stats=field.statistics();params=field.p
    if field.added_mol<=0 or field.depth<.00005:
        set_colour(stage,entry["material"],initial_colour)
        m.GetVisibilityAttr().Set("invisible");return
    field._geometry()
    concentration=field.mass/field.vol[:,None]/1000. # mol/m3 -> mol/L
    optical=concentration[:,0]*params["amber_sensitivity_l_mol"]+concentration[:,1]*params["blue_sensitivity_l_mol"]
    # Volume-weighted lower decile tints the clear background only once the
    # computed front actually reaches most of the liquid.
    ordering=np.argsort(optical);cumulative=np.cumsum(field.vol[ordering])
    background=float(optical[ordering[min(len(ordering)-1,np.searchsorted(cumulative,.1*cumulative[-1]))]])
    free,bound=field.mass.sum(axis=0)
    # Hue follows the same free/complex optical contributions as attenuation.
    # A mole-fraction blend over-weighted pale free iodine during early binding.
    blue_signal=bound*params["blue_sensitivity_l_mol"]
    amber_signal=free*params["amber_sensitivity_l_mol"]
    blue=float(blue_signal/max(blue_signal+amber_signal,1.e-30))
    final=np.asarray(params["uniform_blue_rgb"])*blue+np.asarray(params["uniform_amber_rgb"])*(1-blue)
    # Glass transmittance and a non-refractive diffuse display proxy are
    # different optical quantities. Using the dark transmission RGB as PBR
    # albedo made a real, spatially concentrated blue field invisible.
    plume_colour=np.asarray(params["plume_blue_rgb"])*blue+np.asarray(params["uniform_amber_rgb"])*(1-blue)
    strength=-math.expm1(-min(30.,background))
    set_colour(stage,entry["material"],np.asarray(initial_colour)*(1-strength)+final*strength)
    cv=stats["concentration_cv"];scale=params["uniformity_cv_scale"]
    opacity=params["plume_max_opacity"]*cv**2/(cv**2+scale**2)
    if opacity<.004:
        m.GetVisibilityAttr().Set("invisible");return
    unit,tets=plume_lattice()
    local=unit.copy();local[:,:,:,:2]*=field.radius
    local[:,:,:,2]=field.floor+unit[:,:,:,2]*field.depth
    sampled=field.sample(local)/1000.
    value=sampled[:,:,:,0]*params["amber_sensitivity_l_mol"]+sampled[:,:,:,1]*params["blue_sensitivity_l_mol"]
    excess=gaussian_filter(np.maximum(0,value-background),.65)
    # Keep pigment just inside the liquid wall and free surface. There is no
    # second dielectric interface: the cloud has zero specular and IOR=1.
    radial=np.linalg.norm(unit[:,:,:,:2],axis=-1)
    excess*=np.clip((.99-radial)/.07,0,1)*np.minimum(1.,np.minimum(unit[:,:,:,2],1-unit[:,:,:,2])/.06)
    peak=float(excess.max())
    if peak<1.e-6:
        m.GetVisibilityAttr().Set("invisible");return
    level=max(1.e-7,params["plume_iso_fraction"]*peak)
    verts,faces=isosurface(local,excess,tets,level)
    if not len(faces):
        m.GetVisibilityAttr().Set("invisible");return
    spacing=(2*field.radius/(unit.shape[0]-1),2*field.radius/(unit.shape[1]-1),field.depth/(unit.shape[2]-1))
    gradients=np.gradient(excess,*spacing)
    coords=np.vstack([(verts[:,0]/field.radius+1)*(unit.shape[0]-1)/2,
                      (verts[:,1]/field.radius+1)*(unit.shape[1]-1)/2,
                      (verts[:,2]-field.floor)/field.depth*(unit.shape[2]-1)])
    normals=-np.stack([map_coordinates(g,coords,order=1,mode="nearest") for g in gradients],axis=1)
    normals/=np.maximum(1.e-20,np.linalg.norm(normals,axis=1,keepdims=True))
    # Orient triangles consistently with the scalar gradient.
    winding=np.cross(verts[faces[:,1]]-verts[faces[:,0]],verts[faces[:,2]]-verts[faces[:,0]])
    flip=np.sum(winding*normals[faces].mean(axis=1),axis=1)<0
    faces[flip]=faces[flip][:,[0,2,1]]
    # Map the normalized-height transport coordinate to the *actual current*
    # closed liquid mesh, including its measured-acceleration slope and ripples.
    # This avoids dye protruding through a tilted / sloshing free surface.
    from scipy.interpolate import LinearNDInterpolator
    liquid=UsdGeom.Mesh(stage.GetPrimAtPath(entry["mesh"]))
    liquid_local=r.inv().apply(np.asarray(liquid.GetPointsAttr().Get(),float)-p)
    top=topology()[0][:,2]>.5
    surface=LinearNDInterpolator(liquid_local[top,:2],liquid_local[top,2])(verts[:,:2])
    zeta=np.clip((verts[:,2]-field.floor)/field.depth,0.,1.)
    verts[:,2]=field.floor+.00002+zeta*np.maximum(.00001,surface-field.floor-.00004)
    winding=np.cross(verts[faces[:,1]]-verts[faces[:,0]],verts[faces[:,2]]-verts[faces[:,0]])
    normals=np.zeros_like(verts)
    for col in range(3):np.add.at(normals,faces[:,col],winding)
    normals/=np.maximum(1.e-20,np.linalg.norm(normals,axis=1,keepdims=True))
    m.GetPointsAttr().Set(vectors(r.apply(verts)+p));m.GetNormalsAttr().Set(vectors(r.apply(normals)))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),3,dtype=np.int32)))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
    m.CreateDoubleSidedAttr().Set(True);m.GetVisibilityAttr().Set("inherited")
    shader=UsdShade.Shader(stage.GetPrimAtPath(matpath+"/Surface"))
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float,plume_colour)))
    alpha=float(opacity*(-math.expm1(-min(30.,peak))))
    shader.GetInput("opacity").Set(alpha)
    mdl=UsdShade.Shader(stage.GetPrimAtPath(matpath+"/Pigment"))
    mdl.GetInput("diffuse_color_constant").Set(Gf.Vec3f(*map(float,plume_colour)))
    mdl.GetInput("opacity_constant").Set(alpha)
