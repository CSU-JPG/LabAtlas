"""Conservative lumped material mass/COM/inertia and visible fill state, without CFD."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from .scene import ROOTS, apply_refraction_shadow_flags


def _shift(mass,delta):
    return mass*(np.dot(delta,delta)*np.eye(3)-np.outer(delta,delta))

def _dense_profile(table):
    table=np.asarray(table,float)
    z=np.unique(np.r_[np.linspace(table[0,0],table[-1,0],1025),table[:,0]])
    radius=np.interp(z,table[:,0],table[:,2])
    area=np.pi*np.maximum(0.,radius-.00008)**2
    volume=np.r_[0.,np.cumsum((area[1:]+area[:-1])*.5*np.diff(z))]*1e6
    return np.column_stack((z,volume,radius))

def profile(stage,path,kind):
    prim=stage.GetPrimAtPath(path)
    attr=prim.GetAttribute('liquid:levelVolume')
    if attr and attr.HasAuthoredValueOpinion():return _dense_profile(attr.Get())
    attr=prim.GetAttribute('bottle:levelVolume')
    if attr and attr.HasAuthoredValueOpinion():return _dense_profile(attr.Get())
    # Engineering tip variants carry their measured shell sections in the asset.
    # Prefer the active exported geometry over the legacy task 120mm fallback.
    attr=prim.GetAttribute('tip:levelVolumeRadius')
    if attr and attr.HasAuthoredValueOpinion():return _dense_profile(attr.Get())
    raise ValueError('Missing liquid profile: '+path)


def properties(dry,table,volume_ml,mass_g,pellet_g=0):
    dry_mass,dry_com,dry_I=dry
    if volume_ml<=1e-12 or mass_g<=1e-12:return dry_mass,dry_com.copy(),dry_I.copy()
    volume=np.linspace(0,volume_ml,257);mid=(volume[:-1]+volume[1:])/2
    z=np.interp(mid,table[:,1],table[:,0]);r=np.interp(z,table[:,0],table[:,2])
    mass=mass_g*.001;pellet_mass=min(mass,pellet_g*.001);liquid_mass=mass-pellet_mass
    dm=liquid_mass/len(mid);com_liquid=np.array([0.,0.,z.mean()]);pellet_com=np.array([0.,0.,.004])
    inertia_liquid=np.diag([np.sum(dm*(r*r/4+(z-z.mean())**2))]*2+[np.sum(dm*r*r/2)])
    pellet_inertia=np.diag([pellet_mass*(3*.003**2+.001**2)/12]*2+[pellet_mass*.003**2/2])
    total=dry_mass+mass;com=(dry_mass*dry_com+liquid_mass*com_liquid+pellet_mass*pellet_com)/total
    inertia=dry_I+_shift(dry_mass,dry_com-com)+inertia_liquid+_shift(liquid_mass,com_liquid-com)+pellet_inertia+_shift(pellet_mass,pellet_com-com)
    return total,com,inertia


def _mesh(stage,path,table,volume_ml,material):
    root=stage.GetPrimAtPath(path)
    mesh=UsdGeom.Mesh.Get(stage,path+'/MaterialFill')
    if not mesh:mesh=UsdGeom.Mesh.Define(stage,path+'/MaterialFill')
    prim=mesh.GetPrim();UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        'enableFastRefractionShadow',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
    UsdGeom.Imageable(prim).CreateVisibilityAttr('inherited' if volume_ml>1e-8 else 'invisible')
    if volume_ml<=1e-8:return
    bottom=float(table[0,0]+.00015);top=float(np.interp(volume_ml,table[:,1],table[:,0]))
    if top<=bottom:top=bottom+.0001
    levels=np.linspace(bottom,top,14);angles=np.arange(48)*2*math.pi/48;points=[]
    for z in levels:
        radius=max(.00015,float(np.interp(z,table[:,0],table[:,2]))-.0002)
        points.extend((radius*math.cos(a),radius*math.sin(a),z) for a in angles)
    counts=[];indices=[]
    for k in range(len(levels)-1):
        for j in range(48):counts.append(4);indices.extend([k*48+j,k*48+(j+1)%48,(k+1)*48+(j+1)%48,(k+1)*48+j])
    counts.extend([48,48]);indices.extend(reversed(list(range(48))));indices.extend(range((len(levels)-1)*48,len(levels)*48))
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points]);mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased(mesh).ComputeExtent(mesh.GetPointsAttr().Get()))


def _material(stage,path,color):
    material=UsdShade.Material.Define(stage,path);shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface');shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.19);shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.83)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');return material

class MaterialState:
    def __init__(self,stage,meta,views=None):
        self.stage,self.meta,self.views=stage,meta,views
        apply_refraction_shadow_flags(stage)
        self.targets={name:(m['body'],'tube') for name,m in meta['tubes'].items()}
        self.targets.update(sample_bottle=(ROOTS['SampleBottle']+'/Bottle','bottle'),wash_bottle=(ROOTS['WashBottle']+'/Bottle','bottle'),
            waste=(ROOTS['WasteTube']+'/Body','waste'),pipettor=(ROOTS['PipettorSet']+'/Pipettor/Tip','tip'))
        self.targets={name:value for name,value in self.targets.items() if stage.GetPrimAtPath(value[0]) and stage.GetPrimAtPath(value[0]).IsActive()}
        self.dry={};self.profiles={};self.last={};self.actual={};stored=meta.get('material_dry_properties',{}) if meta.get('material_inertia_frame')=='body' else {}
        for name,(path,kind) in self.targets.items():
            prim=stage.GetPrimAtPath(path);ma=UsdPhysics.MassAPI(prim)
            if name in stored:
                data=stored[name];self.dry[name]=(data['mass_kg'],np.asarray(data['com_m']),np.asarray(data['inertia_kg_m2']))
            else:
                q=ma.GetPrincipalAxesAttr().Get()
                axes=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
                inertia=axes@np.diag(np.asarray(ma.GetDiagonalInertiaAttr().Get(),float))@axes.T
                self.dry[name]=(float(ma.GetMassAttr().Get()),np.asarray(ma.GetCenterOfMassAttr().Get(),float),inertia)
            self.profiles[name]=profile(stage,path,kind)
        meta['material_inertia_frame']='body'
        meta['material_dry_properties']={name:{'mass_kg':dry[0],'com_m':dry[1].tolist(),'inertia_kg_m2':dry[2].tolist()} for name,dry in self.dry.items()}
        from .material_visuals import MaterialVisuals
        self.visuals=MaterialVisuals(stage,self.targets,self.profiles)

    def refresh_visuals(self,process,time_code=None):
        """Update visible composition/meniscus pose and optional playback samples."""
        self.visuals.apply(process,time_code=time_code)

    def apply(self,process,*,native=False):
        for name,(path,kind) in self.targets.items():
            contents=process.tip if name=='pipettor' else process.contents(name)
            values=(float(contents.carrier_ml),float(contents.mass_g),float(contents.pellet_g))
            if self.last.get(name)==values and (not native or name in self.actual):continue
            mass,com,inertia=properties(self.dry[name],self.profiles[name],*values)
            ma=UsdPhysics.MassAPI(self.stage.GetPrimAtPath(path));ma.CreateMassAttr(mass);ma.CreateCenterOfMassAttr(Gf.Vec3f(*com))
            moments,axes=np.linalg.eigh(inertia)
            if np.linalg.det(axes)<0:axes[:,0]*=-1
            q=Rotation.from_matrix(axes).as_quat()
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
            ma.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
            if native and path in self.views:
                view=self.views[path];view.set_masses([[mass]]);view.set_coms([com.tolist()],[[1.,0.,0.,0.]])
                view.set_inertias([inertia.reshape(9).tolist()])
                actual=float(view.get_masses().numpy().reshape(-1)[0]);actual_com=view.get_coms()[0].numpy()[0]
                actual_I=view.get_inertias().numpy().reshape(-1,3,3)[0]
                if abs(actual-mass)>1e-7 or np.linalg.norm(actual_com-com)>1e-6 or not np.allclose(actual_I,inertia,rtol=1e-4,atol=1e-10):
                    raise RuntimeError('Native material mass/COM/inertia did not apply: '+name)
                self.actual[name]={'mass_kg':actual,'com_m':actual_com.tolist(),'inertia_kg_m2':actual_I.tolist()}
            self.last[name]=values
        self.refresh_visuals(process)
        return self.actual
