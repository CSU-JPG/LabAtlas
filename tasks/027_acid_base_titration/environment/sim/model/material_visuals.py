"""Task-owned inventory/transfer rendering; never changes material quantities."""
import math
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf
from .liquid_surface import CavityProfile
from .liquid_material import create

def correct_nozzle_clearance(stage,body_path):
    """Engineering fit correction: retain 10 mL below the air-displacement nozzle.
    Shared nozzle originally starts at 108 mm, overlapping the 110.435 mm
    liquid top. Shorten insertion to 116 mm, retain the 143 mm body anchor.
    This does not validate the original seal fit or manufacturer dimensions.
    """
    body=stage.GetPrimAtPath(body_path)
    marker=body.GetAttribute('titration:nozzleClearanceCorrected')
    if marker and marker.Get():return []
    cache=UsdGeom.XformCache()
    body_world=cache.GetLocalToWorldTransform(body)
    correction=Gf.Matrix4d(1.)
    factor=(.143-.116)/(.143-.108)
    correction[2,2]=factor;correction[3,2]=.143*(1-factor)
    edits=[]
    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh) or 'SM_Nozzle' not in str(prim.GetPath()):continue
        world=cache.GetLocalToWorldTransform(prim)
        parent_world=cache.GetLocalToWorldTransform(prim.GetParent())
        matrix=world*body_world.GetInverse()*correction*body_world*parent_world.GetInverse()
        edits.append((prim,matrix))
    for prim,matrix in edits:
        xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix='taskNozzleClearance').Set(matrix)
    body.CreateAttribute('titration:nozzleClearanceCorrected',Sdf.ValueTypeNames.Bool).Set(True)
    return [str(prim.GetPath()) for prim,_ in edits]

def apply_tip_polymer(stage,tip_path):
    """Task-only PP transmission; opacity cutouts are not translucent polymer.
    NVIDIA OmniSurface_Transmission: transmission models light through material;
    geometry opacity cuts away the surface. Optical values are look estimates.
    """
    path='/World/Experiment/Flows/TipPolypropylene'
    material=create(stage,path)
    shader=UsdShade.Shader(stage.GetPrimAtPath(path+'/WaterMdl'))
    for name,value in [('diffuse_reflection_weight',.06),
                       ('specular_transmission_weight',.94),
                       ('specular_reflection_ior',1.49),
                       ('specular_reflection_roughness',.08),
                       ('specular_transmission_scattering_depth',.01)]:
        shader.GetInput(name).Set(value)
    shader.GetInput('specular_transmission_color').Set(Gf.Vec3f(.97,.98,.985))
    shader.CreateInput('diffuse_reflection_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.96,.975,.985))
    bound=[]
    for prim in Usd.PrimRange(stage.GetPrimAtPath(tip_path)):
        if not prim.IsA(UsdGeom.Mesh) or 'TaskLiquid' in str(prim.GetPath()):continue
        previous=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if previous and str(previous.GetPath()).endswith(('/MAT_PP_Tip','/TipPolypropylene')):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
            bound.append(str(prim.GetPath()))
    return bound

class MaterialVisuals:
    def __init__(self,p):
        self.p=p; self.stage=p.stage
        self.tip=p.meta['objects']['Pipettor']['path']+'/Pipettor/Tip'
        if not p.meta.get("authored_apparatus", False):
            correct_nozzle_clearance(self.stage,p.meta['objects']['Pipettor']['body'])
        apply_tip_polymer(self.stage,self.tip)
        self.material = create(self.stage, '/World/Experiment/Flows/WaterMaterial', roughness=.045)
        self.drop_prims = []
        burette = self.stage.GetPrimAtPath(p.meta['objects']['Burette']['body'])
        self.outlet_radius = float(burette.GetAttribute('burette:outletRadius').Get())
        self.pendant = UsdGeom.Sphere.Define(self.stage, '/World/Experiment/Flows/BurettePendant')
        self.pendant.CreateRadiusAttr(1.)
        self.pendant_xf = UsdGeom.Xformable(self.pendant).AddTransformOp()
        self.bind(self.pendant)
        # Actual inner shell rings in 032/.source/build_blender.py.
        z=np.array([0.,.012,.040,.070,.105,.120])
        r=np.array([.0008,.0016,.0036,.0061,.0084,.0088])
        dv=np.pi*np.diff(z)*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)/3*1e6
        self.cavity=CavityProfile(np.column_stack([z,np.r_[0.,np.cumsum(dv)],r]))
        self.mesh=UsdGeom.Mesh.Define(self.stage,self.tip+'/TaskLiquid')
        self.mesh.CreateSubdivisionSchemeAttr('none');self.mesh.CreateDoubleSidedAttr(True);self.bind(self.mesh)
        n=48
        self.points=np.array([[rr*.985*math.cos(j*2*math.pi/n),rr*.985*math.sin(j*2*math.pi/n),zz] for zz,rr in zip(z,r) for j in range(n)])
        self.faces=[[i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j] for i in range(len(z)-1) for j in range(n)]
        self.faces += [list(range(n-1,-1,-1)),list(range((len(z)-1)*n,len(z)*n))]
        self.pending={};self.drops=[];self.last_time=-1.;self.signature=None
        self.flask_impacts = []
        self.flask_waves = []
        self.last_jet_pulse = -1.
        for name in p.states:
            curve=UsdGeom.BasisCurves.Define(self.stage,'/World/Experiment/Flows/'+name)
            curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2]);curve.CreateWidthsAttr([.0012]);curve.SetWidthsInterpolation(UsdGeom.Tokens.constant);curve.CreateVisibilityAttr('invisible')
            self.bind(curve)
    def bottle_jet(self,event,interval):
        if event is None:
            self.jet("BaseBottle", None)
            return
        p=self.p;up=p.up('BaseBottle');down=np.array([0.,0.,-1.])
        lip=down-up*np.dot(down,up);lip/=max(np.linalg.norm(lip),1e-9)
        start=p.opening('BaseBottle')+lip*float(p.meta['objects']['BaseBottle']['opening_radius_m'])*.92
        rate=event['volume_ml']*1e-6/max(interval,1./240)
        self.jet("BaseBottle", (start, self.end(event['destination'], start), rate, 0.))

    def jet(self, name, sample):
        """A closed refractive jet, driven by transferred volume and gravity."""
        mesh = UsdGeom.Mesh.Define(self.stage, f"/World/Experiment/Flows/{name}Jet")
        curve = UsdGeom.BasisCurves(self.stage.GetPrimAtPath(f"/World/Experiment/Flows/{name}"))
        curve.CreateVisibilityAttr('invisible')
        mesh.CreateVisibilityAttr('inherited' if sample is not None else 'invisible')
        if sample is None:
            return
        start, end, rate, minimum_radius = sample
        end[2] = min(end[2], start[2] - .001)
        self.bind(mesh)
        mesh.CreateSubdivisionSchemeAttr('none')
        segments, rings = 16, 6
        angles = np.arange(segments) * (math.tau / segments)
        ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(segments)))
        centers = np.linspace(start, end, rings)
        entry_speed = rate / (math.pi * self.outlet_radius**2) if name == "Burette" else .35
        speed = np.sqrt(entry_speed**2 + 2 * 9.81 * np.maximum(0., start[2] - centers[:, 2]))
        radii = np.maximum(np.sqrt(rate / (math.pi * speed)), minimum_radius)
        points = (centers[:, None, :] + radii[:, None, None] * ring).reshape(-1, 3)
        faces = []
        for k in range(rings - 1):
            for j in range(segments):
                a = k * segments + j
                b = k * segments + (j + 1) % segments
                faces.append([a, a + segments, b + segments, b])
        faces.extend([list(range(segments)), list(range(rings * segments - 1, (rings - 1) * segments - 1, -1))])
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])

    def bind(self,geom):
        geom.CreatePurposeAttr('render')
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(self.material)
        UsdGeom.PrimvarsAPI(geom.GetPrim()).CreatePrimvar('enableFastRefractionShadow',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
    def start(self,name):
        if name=='PipetteLiquid':return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.tip)).Transform(Gf.Vec3d(0)))
        if name in ('Burette','Funnel','Indicator'):return self.p.point(name,[0,0,0])
        if name=='WashBottle':return self.p.point(name,[0,.07,.1255])
        return self.p.opening(name)
    def end(self,destination,start):
        if destination not in self.p.meta['objects']:
            return self.p.spill_stream_end(start)
        if destination in self.p.liquid_profiles:
            world = self.p.matrix(destination)
            normal = world[:3, 2] / np.linalg.norm(world[:3, 2])
            height = self.p._cavity(destination).surface_height(self.p.states[destination].volume_ml, normal)
            return np.array([start[0], start[1], height + world[3, 2]])
        return self.p.opening(destination)
    def update(self):
        p=self.p;now=p.time_s
        interval=max(0.,now-self.last_time) if self.last_time>=0 else 0.
        matrix=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.tip)))
        normal=matrix[:3,2];normal=normal/np.linalg.norm(normal);volume=p.states['PipetteLiquid'].volume_ml
        self.mesh.CreateVisibilityAttr('inherited' if volume>1e-5 else 'invisible')
        signature=np.r_[volume,normal]
        if volume>1e-5 and (self.signature is None or not np.allclose(signature,self.signature,atol=1e-10,rtol=0)):
            _,polygons=p._clip_volume(self.points,self.faces,normal,self.cavity.surface_height(volume,normal))
            vertices=[];counts=[];indices=[]
            for polygon in polygons:
                offset=len(vertices);vertices.extend(polygon);counts.append(len(polygon));indices.extend(range(offset,len(vertices)))
            self.mesh.CreatePointsAttr([Gf.Vec3f(*map(float,v)) for v in vertices])
            self.mesh.CreateFaceVertexCountsAttr(counts);self.mesh.CreateFaceVertexIndicesAttr(indices);self.signature=signature
        previous_time = self.last_time
        if now < previous_time:
            self.pending.clear()
            self.drops.clear()
            self.flask_impacts.clear()
            self.last_jet_pulse = -1.
            previous_time = -1.
        self.last_time = now
        fresh = [event for event in p.events
                 if 'source' in event and previous_time < event['time_s'] <= now]
        burette_events = [event for event in fresh if event["source"] == "Burette"]
        burette_rate_ml_s = sum(event["volume_ml"] for event in burette_events) / max(interval, 1. / 240)
        # Compare discharge with a few detached drops per second. This is a
        # rendering transition driven by delivered flow, independent of valve angle.
        coarse_burette = burette_rate_ml_s > .075
        for name in ("Burette", "PipetteLiquid"):
            events = burette_events if name == "Burette" else [event for event in fresh if event["source"] == name]
            sample = None
            if events and (name != "Burette" or coarse_burette):
                start = self.start(name)
                end = self.end(events[-1]["destination"], start)
                rate = sum(event["volume_ml"] for event in events) * 1e-6 / max(interval, 1. / 240)
                sample = start, end, rate, 0. if name == "Burette" else .00048
                if events[-1]["destination"] == "Flask1" and now - self.last_jet_pulse >= .14:
                    fall = math.sqrt(2. * max(.001, start[2] - end[2]) / 9.81)
                    self.flask_impacts.append((now + fall, end, .00013))
                    self.last_jet_pulse = now
            self.jet(name, sample)
        if coarse_burette:
            self.pending.pop("Burette", None)
        for event in p.events:
            if 'source' not in event or event["destination"] == "PipetteLiquid" or now - event["time_s"] > .06:
                continue
            name = event["source"]
            if name in ("Burette", "PipetteLiquid", "Indicator", "BaseBottle"):
                continue
            curve = UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/World/Experiment/Flows/'+name))
            start = self.start(name)
            end = self.end(event['destination'], start)
            curve.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in (start, end)])
        for event in fresh:
            name = event["source"]
            if name != "Indicator" and (name != "Burette" or coarse_burette):
                continue
            UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/World/Experiment/Flows/'+name)).CreateVisibilityAttr('invisible')
            self.pending[name] = self.pending.get(name, 0.) + event['volume_ml']
            threshold = .025 if name == 'Burette' else p.parameters['indicator_drop_ml']
            while self.pending[name] >= threshold - 1e-9:
                self.pending[name] -= threshold
                start = self.start(name)
                end = self.end(event['destination'], start)
                radius = (3 * threshold * 1e-6 / (4 * math.pi)) ** (1 / 3)
                start[2] -= radius
                born = event['time_s']
                self.drops.append((born, start, end, radius))
                if event["destination"] == "Flask1":
                    fall = (math.sqrt(.15**2 + 2. * 9.81 * max(.001, start[2] - end[2])) - .15) / 9.81
                    self.flask_impacts.append((born + fall, end, .00034))
        pendant_ml = self.pending.get("Burette", 0.) if burette_events and not coarse_burette else 0.
        self.pendant.CreateVisibilityAttr('inherited' if pendant_ml > .001 else 'invisible')
        if pendant_ml > .001:
            radius = (3 * pendant_ml * 1e-6 / (4 * math.pi)) ** (1 / 3)
            center = self.start("Burette")
            center[2] -= 1.27 * radius
            pose = Gf.Matrix4d(1.)
            pose.SetScale(Gf.Vec3d(.89 * radius, .89 * radius, 1.27 * radius))
            pose.SetTranslateOnly(Gf.Vec3d(*map(float, center)))
            self.pendant_xf.Set(pose)
        bottle_events=[e for e in p.events if e.get('source')=='BaseBottle' and e.get('destination')=='Funnel' and now-e['time_s']<=.06]
        self.bottle_jet(bottle_events[-1] if bottle_events else None,interval)
        self.drops=[d for d in self.drops if .15*(now-d[0])+4.905*(now-d[0])**2<max(.001,d[1][2]-d[2][2])]
        while len(self.drop_prims) < len(self.drops):
            sphere = UsdGeom.Sphere.Define(self.stage, f"/World/Experiment/Flows/Drop{len(self.drop_prims)}")
            transform = UsdGeom.Xformable(sphere)
            transform.ClearXformOpOrder()
            translate = transform.AddTranslateOp()
            self.bind(sphere)
            self.drop_prims.append((sphere, translate))
        for i, (sphere, translate) in enumerate(self.drop_prims):
            if i >= len(self.drops):
                sphere.MakeInvisible()
                continue
            born, start, _, radius = self.drops[i]
            age = now - born
            position = start - np.array([0., 0., .15*age + 4.905*age*age])
            sphere.CreateRadiusAttr().Set(radius)
            sphere.CreateExtentAttr().Set([Gf.Vec3f(-radius), Gf.Vec3f(radius)])
            translate.Set(Gf.Vec3d(*map(float, position)))
            sphere.MakeVisible()
        self.flask_impacts = [(time, point, amplitude) for time, point, amplitude in self.flask_impacts
                              if now - time < .55]
        self.flask_waves = [(now - time, point, amplitude) for time, point, amplitude in self.flask_impacts
                            if time <= now]
