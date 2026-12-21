"""Free surfaces, gravity-driven droplets and the hydrated gel appearance."""

import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from .scene import CONTAINERS, DROPPERS, TUBE, pipette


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


class CupLiquid:
    def __init__(self,stage,name,material,vessel):
        self.mesh = _mesh(stage,CONTAINERS[name]+"/SampleLiquid",material)
        self.last = None
        self.angle = np.linspace(0,math.tau,36,endpoint=False)
        self.radius = vessel.radius-.00020
        self.xy = self.radius*np.column_stack((np.cos(self.angle),np.sin(self.angle)))
        self.z0 = vessel.bottom+.00018
        self.z1 = vessel.rim-.00030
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
        stamp = (round(volume,4),*np.round(up,4))
        if stamp == self.last:
            return
        self.last = stamp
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


def _motion_op(shape, name="translate"):
    op = next((o for o in shape.GetOrderedXformOps() if
               o.GetName()==f"xformOp:{name}"),None)
    if op is not None:
        return op
    return shape.AddTranslateOp() if name=="translate" else shape.AddScaleOp()


def _rings(mesh,radius_fn,heights,*,meniscus=0):
    """Closed rounded-bottom mesh with a shared annular top."""
    theta = np.linspace(0,math.tau,48,endpoint=False)
    points = []
    for index,z in enumerate(heights):
        r = radius_fn(index,theta)
        points.extend(np.column_stack((r*np.cos(theta),r*np.sin(theta),
                                       np.broadcast_to(z,theta.shape))))
    n = len(theta)
    if meniscus:
        top = np.array(points[-n:])
        top[:,:2] *= .72
        top[:,2] -= meniscus
        points.extend(top)
    rings = len(points)//n
    faces = [list(reversed(range(n)))]
    for row in range(rings-1):
        for i in range(n):
            j = (i+1)%n
            faces.append([row*n+i,row*n+j,(row+1)*n+j,(row+1)*n+i])
    faces.append(list(range((rings-1)*n,rings*n)))
    _geometry(mesh,points,faces)


def _round_bore(z,bottom,radius):
    cap = min(z-bottom-radius,0.)
    return math.sqrt(max(1e-12,radius**2-cap**2))


class CylinderLiquid(CupLiquid):
    def update(self, volume, orientation):
        up = orientation.inv().apply([0,0,1])
        if volume<.001 or up[2]<.998:
            self.last = None
            super().update(volume,orientation)
            return
        self.mesh.MakeVisible()
        v = volume*1e-6/(math.pi*(self.radius+.00020)**2)
        height = min(self.z1-.00025,self.z0-.00018+v)
        slope = -(self.xy@up[:2])/up[2]
        stamp = round(height,6), *np.round(up,5)
        if stamp==self.last:
            return
        self.last = stamp
        # The free surface has a raised glass edge and dips to the reading at
        # its centre. The controller and the view use the same cavity profile.
        radii = lambda i,a: np.full(a.shape, self.radius)
        _rings(self.mesh,radii,[self.z0,height+.00027+slope.mean()],meniscus=.00027)


class TubeLiquid:
    def __init__(self, stage, vessel, parent):
        self.vessel = vessel
        mat = _water(stage,parent+"/SampleTint",(1.,1.,1.),.017)
        self.mdl = UsdShade.Shader.Get(stage,mat.GetPath().AppendChild("Glass"))
        self.preview = UsdShade.Shader.Get(stage,mat.GetPath().AppendChild("Solution"))
        self.liquid = _mesh(stage,TUBE+"/SampleLiquid",mat)
        gel_mat = _surface(stage,parent+"/HydratedGel",(.83,.88,.89),.75)
        shader = UsdShade.Shader.Get(stage,gel_mat.GetPath().AppendChild("Solution"))
        shader.GetInput("roughness").Set(.31)
        shader.GetInput("clearcoat").Set(.13)
        self.gel_opacity = shader.GetInput("opacity")
        self.gel = _mesh(stage,TUBE+"/HydratedGel",gel_mat)
        self.last = None
        self.last_gel = None
        for mesh in (self.liquid,self.gel):
            mesh.MakeInvisible()
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(mesh==self.gel)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(TUBE+"/Visuals")):
            if prim.IsA(UsdGeom.Mesh):
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(True)

    def update(self, volume, orientation, red, gel):
        if volume<.001:
            self.liquid.MakeInvisible()
            self.gel.MakeInvisible()
            return
        self.liquid.MakeVisible()
        v = self.vessel
        up = orientation.inv().apply([0,0,1])
        radius = v.radius-.00017
        bottom = v.bottom+.00013
        level = v.level(volume)
        theta = np.linspace(0,math.tau,48,endpoint=False)
        gelled = gel>=.018
        # Represent the gel and free supernatant as adjacent optical volumes.
        # Intersecting translucent surfaces over-darken the true sample here.
        if gelled:
            g_bottom = bottom+.00031
            top = min(level-.0030,g_bottom+.0012+gel*.023)
            ripple = .52*np.sin(3*theta+.4)+.34*np.sin(5*theta-1.1)+.14*np.cos(9*theta)
            interface = top+min(.00082,(top-g_bottom)*.12)*ripple
        else:
            self.gel.MakeInvisible()

        stamp = tuple(round(x,5) for x in (level,*up))+(round(gel,3),)
        if self.last!=stamp:
            slope = -radius*(up[0]*np.cos(theta)+up[1]*np.sin(theta))/max(up[2],.25)
            if gelled:
                z = [interface+.00011, *np.linspace(top+.0010,level-.00155,6)]
            else:
                z = list(np.linspace(bottom+.00007,max(bottom+.00012,level-.0015),11))
            z.append(level+slope)

            def liquid_ring(i,a):
                if gelled:
                    return np.full(a.shape,radius)
                height = z[i] if i<len(z)-1 else level
                return np.full(a.shape,_round_bore(height,bottom,radius))

            _rings(self.liquid,liquid_ring,z,meniscus=.00026)
            self.last = stamp
        tint = np.array([.994,.997,1.0])*(1-red)+np.array([.965,.026,.248])*red
        _tint_input(self.mdl).Set(Gf.Vec3f(*tint))
        self.preview.GetInput("diffuseColor").Set(Gf.Vec3f(*tint))
        if not gelled:
            return
        self.gel.MakeVisible()
        gel_stamp = (round(gel,3),round(level,5))
        if self.last_gel==gel_stamp:
            return
        g_radius = radius*.94
        heights = list(np.linspace(g_bottom+.00012,top-.0009,9)) + [interface]

        def gel_ring(i,a):
            if i==len(heights)-1:
                return radius*(.89+.032*np.sin(5*a+.2))
            return _round_bore(heights[i],g_bottom,g_radius)*(
                .97+.037*np.sin(5*a+.46*i)+.023*np.cos(3*a))

        _rings(self.gel,gel_ring,heights)
        self.gel_opacity.Set(min(.64,.24+.46*gel))
        self.last_gel = gel_stamp


class Visuals:
    def __init__(self,stage,model,poses):
        root = "/World/VisualLiquids"
        UsdGeom.Scope.Define(stage,root)
        self.water = _water(stage,root+"/ClearLiquid")
        self.tube = TubeLiquid(stage,model.vessels["tube"],root)
        self.cups = {n:(CylinderLiquid if n in model.cylinders else CupLiquid)(
            stage,n,self.water,model.vessels[n]) for n in model.pourers}
        self.streams = {}
        for name in model.pourers:
            curve = UsdGeom.BasisCurves.Define(stage,root+"/"+name+"Stream")
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateWidthsAttr().Set(Vt.FloatArray([.0021]))
            UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(self.water)
            curve.MakeInvisible()
            self.streams[name] = curve
        self.bottles,self.pipes,self.bulbs = {},{},{}
        for name in model.bottles:
            for paths,container,z in (
                (self.bottles,DROPPERS[name]+"/StockSolution",.0189),
                (self.pipes,pipette(name)+"/RetainedSolution",.00169)):
                cylinder = UsdGeom.Cylinder.Define(stage,container)
                cylinder.CreateRadiusAttr(z)
                _bind_liquid(cylinder.GetPrim(), self.water)
                paths[name] = (cylinder,_motion_op(cylinder))
            bulb = UsdGeom.Xformable(stage.GetPrimAtPath(pipette(name)+"/RubberBulb"))
            self.bulbs[name] = _motion_op(bulb,"scale")
        self.drops = []
        for index in range(8):
            ball = UsdGeom.Sphere.Define(stage,root+f"/FallingDrop_{index}")
            UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(self.water)
            self.drops.append((ball,_motion_op(ball)))

    def update(self,model,poses):
        self.tube.update(model.ml("tube"),poses["tube"][1],model.red,model.gel)
        for name,cup in self.cups.items():
            p,r = poses[name]
            cup.update(model.ml(name),r)
            stream = self.streams[name]
            points = [q.position for q in model.parcels if q.source==name and q.wall is None]
            if not points:
                stream.MakeInvisible()
                continue
            if model.quiet[name]<4:
                points.append(p+r.apply(model.vessels[name].lip))
            if len(points)==1:
                points.append(points[0]+[0,0,.003])
            stream.MakeVisible()
            stream.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(points,dtype=np.float32)))
            stream.CreateCurveVertexCountsAttr().Set(Vt.IntArray([len(points)]))
            stream.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(
                [np.min(points,axis=0)-.002,np.max(points,axis=0)+.002],dtype=np.float32)))
        for name,(bottle,transform) in self.bottles.items():
            h = model.bottle_level(name)-model.bottles[name]["xyz"][2]-.0032
            bottle.CreateHeightAttr().Set(h)
            transform.Set(Gf.Vec3d(0,0,.0032+h/2))
            pipe, shift = self.pipes[name]
            if model.pipette[name]>.002:
                h = .061*min(1.,model.pipette[name]/(math.pi*.00169**2*.061*1e6))
                pipe.MakeVisible()
                pipe.CreateHeightAttr().Set(h)
                shift.Set(Gf.Vec3d(0,0,-.056+h/2))
            else:
                pipe.MakeInvisible()
            sx = 1-model.squeezed[name]/.017
            self.bulbs[name].Set(Gf.Vec3f(sx,1+.10*(1-sx),1))
        drops = [p for p in model.parcels if p.source in model.bottles]
        for i,(ball,position) in enumerate(self.drops):
            if i>=len(drops):
                ball.MakeInvisible()
                continue
            ball.MakeVisible()
            ball.CreateRadiusAttr().Set(drops[i].radius)
            position.Set(Gf.Vec3d(*map(float,drops[i].position)))

