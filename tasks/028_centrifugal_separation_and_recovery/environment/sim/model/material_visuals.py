"""Volume-matched, gravity-level contents for the teaching workflow, not CFD."""
import math
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


class VisualSamples:
    """Hold old values until a change, then author its animation sample."""
    def __init__(self):
        self.previous = {}

    def set(self, attribute, value, time_code=None):
        key = str(attribute.GetPath())
        old = self.previous.get(key)
        if old is None or old[0]!=value:attribute.Set(value)
        if time_code is None:
            self.previous[key]=(value,None)
            return
        if time_code is not None:
            t = float(time_code)
            if old is not None and old[1] is not None and t > old[1] + 1:
                attribute.Set(old[0], Usd.TimeCode(t-1))
            attribute.Set(value, Usd.TimeCode(t))
        self.previous[key] = (value, None if time_code is None else float(time_code))


class _SurfaceGeometry(tuple):
    """Keep the existing five-value geometry interface and tag its top faces."""
    def __new__(cls, values, meniscus_faces):
        result=super().__new__(cls,values)
        result.meniscus_faces=tuple(meniscus_faces)
        return result


class Cavity:
    """Axisymmetric measured inner profile with a finely sampled conical tip."""
    def __init__(self, table):
        self.table = np.asarray(table, float)
        self.z = np.linspace(self.table[0, 0], self.table[-1, 0], 513)
        self.radius = np.maximum(0., np.interp(self.z, self.table[:, 0],
                                              self.table[:, 2])-.00008)
        self.area = math.pi*self.radius**2
        self.capacity = float(np.trapezoid(self.area, self.z))*1e6
        self.levels = np.unique(np.r_[np.linspace(self.z[0], self.z[-1], 65),
                        self.table[:, 0] if len(self.table) < 80 else []])
        self.angles = np.arange(48)*math.tau/48
        radii = np.maximum(.000001, np.interp(self.levels, self.z, self.radius))
        self.shell = np.stack([radii[:, None]*np.cos(self.angles),
                              radii[:, None]*np.sin(self.angles),
                              np.broadcast_to(self.levels[:, None], (len(radii),48))],
                             axis=2).reshape(-1, 3)
        self.faces = [[k*48+j, k*48+(j+1)%48, (k+1)*48+(j+1)%48,
                       (k+1)*48+j] for k in range(len(self.levels)-1)
                      for j in range(48)]
        self.quads=np.asarray(self.faces,dtype=int)
        self.faces += [list(reversed(range(48))),
                       list(range((len(self.levels)-1)*48, len(self.levels)*48))]

    def plane(self, volume_ml, up):
        n = np.asarray(up, float); n /= np.linalg.norm(n)
        horizontal = float(np.linalg.norm(n[:2]))
        def contained(height):
            if horizontal < 1e-9:
                cum = np.r_[0., np.cumsum((self.area[1:]+self.area[:-1])*.5*np.diff(self.z))]
                return float(np.interp(height/n[2], self.z, cum))*1e6
            c = np.clip((height-n[2]*self.z)/np.maximum(horizontal*self.radius,1e-14), -1., 1.)
            fraction = (np.arccos(-c)+c*np.sqrt(np.maximum(0.,1-c*c)))/math.pi
            return float(np.trapezoid(self.area*fraction, self.z))*1e6
        projected = self.shell@n
        lo, hi = float(projected.min()), float(projected.max())
        demand = min(max(0., float(volume_ml)), self.capacity*.9999)
        for _ in range(31):
            mid=(lo+hi)*.5
            if contained(mid)<demand: lo=mid
            else: hi=mid
        return n, (lo+hi)*.5

    def mesh(self, volume_ml, up=(0.,0.,1.), meniscus_m=.00020):
        """Clip the cavity by a horizontal world plane and add a wetting edge."""
        n, height = self.plane(volume_ml, up)
        signed = self.shell@n-height
        points=list(self.shell);lookup={};faces=[];boundary={}
        def vertex(point):
            key=tuple(np.round(point, 10))
            if key not in lookup:
                lookup[key]=len(points); points.append(np.asarray(point,float))
            return lookup[key]
        active=np.flatnonzero(np.any(signed[self.quads]<=0,axis=1))
        for face in [self.faces[int(i)] for i in active]+self.faces[-2:]:
            d=signed[face]
            if np.all(d<=0):
                faces.append(list(face)); continue
            if np.all(d>0): continue
            polygon=[]
            for i,j in zip(face, face[1:]+face[:1]):
                a,b=self.shell[i],self.shell[j]; da,db=signed[i],signed[j]
                if da<=0:polygon.append(i)
                if (da<=0)!=(db<=0):
                    p=a+(b-a)*da/(da-db);polygon.append(vertex(p))
                    boundary[tuple(np.round(p,10))]=p
            indices=polygon
            if len(set(indices))>=3: faces.append(indices)
        surface_start=len(faces)
        if len(boundary)>=3:
            edge=np.asarray(list(boundary.values())); center=edge.mean(axis=0)
            e1=np.cross(n,[0.,1.,0.])
            if np.linalg.norm(e1)<1e-8: e1=np.cross(n,[1.,0.,0.])
            e1/=np.linalg.norm(e1); e2=np.cross(n,e1)
            angle=np.arctan2((edge-center)@e2,(edge-center)@e1)
            edge=edge[np.argsort(angle)]
            ring=[vertex(p) for p in edge]
            depth=min(abs(meniscus_m), max(0.,height-float((self.shell@n).min()))*.12)
            depth=math.copysign(depth,meniscus_m)
            for fraction in (.92,.72,.4):
                inner=[vertex(center+(p-center)*fraction-n*depth*(1-fraction)**.65) for p in edge]
                for j in range(len(ring)):
                    k=(j+1)%len(ring);faces.append([ring[j],ring[k],inner[k],inner[j]])
                ring=inner
            middle=vertex(center-n*depth)
            for j in range(len(ring)): faces.append([ring[j],ring[(j+1)%len(ring)],middle])
        points=np.asarray(points,float)
        flat=np.concatenate(faces);used=np.unique(flat);mapping=np.full(len(points),-1,dtype=int);mapping[used]=np.arange(len(used))
        points=points[used];faces=[mapping[face].tolist() for face in faces]
        first=np.array([face[:3] for face in faces],dtype=int)
        face_normals=np.cross(points[first[:,1]]-points[first[:,0]],points[first[:,2]]-points[first[:,0]])
        normals=np.zeros_like(points)
        np.add.at(normals,np.concatenate(faces),np.repeat(face_normals,[len(face) for face in faces],axis=0))
        normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
        return _SurfaceGeometry((points,faces,normals,n,height),range(surface_start,len(faces)))


def _material(stage,path):
    material=UsdShade.Material.Define(stage,path)
    shader=UsdShade.Shader.Define(stage,path+'/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.333)
    shader.CreateInput('opacityThreshold',Sdf.ValueTypeNames.Float).Set(0.)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return material,shader


def _water_mdl(stage,material,roughness):
    """Installed OmniSurface dielectric plus interior scattering, not alpha.

    Names and units are from Isaac6.2's official OmniSurface.mdl and
    OmniSurfaceBase.mdl. The latter multiplies depth by metres-per-scene-unit.
    The existing universal PreviewSurface stays as a non-MDL viewer fallback.
    """
    shader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/WaterMDL')
    shader.SetSourceAsset(Sdf.AssetPath('OmniSurface.mdl'),'mdl')
    shader.SetSourceAssetSubIdentifier('OmniSurface','mdl')
    values=[
        ('diffuse_reflection_weight',Sdf.ValueTypeNames.Float,0.),
        ('metalness',Sdf.ValueTypeNames.Float,0.),
        ('specular_reflection_weight',Sdf.ValueTypeNames.Float,1.),
        ('specular_reflection_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(1.)),
        ('specular_reflection_roughness',Sdf.ValueTypeNames.Float,float(roughness)),
        ('specular_reflection_ior',Sdf.ValueTypeNames.Float,1.333),
        ('enable_specular_transmission',Sdf.ValueTypeNames.Bool,True),
        ('specular_transmission_weight',Sdf.ValueTypeNames.Float,1.),
        ('specular_transmission_scatter_anisotropy',Sdf.ValueTypeNames.Float,.2),
        ('specular_transmission_dispersion_abbe',Sdf.ValueTypeNames.Float,0.),
        ('enable_diffuse_transmission',Sdf.ValueTypeNames.Bool,False),
        ('subsurface_weight',Sdf.ValueTypeNames.Float,0.),
        ('coat_weight',Sdf.ValueTypeNames.Float,0.),
        ('emission_weight',Sdf.ValueTypeNames.Float,0.),
        ('thin_walled',Sdf.ValueTypeNames.Bool,False),
        ('enable_opacity',Sdf.ValueTypeNames.Bool,False),
        ('geometry_opacity',Sdf.ValueTypeNames.Float,1.),
    ]
    for name,typ,value in values:shader.CreateInput(name,typ).Set(value)
    shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    material.CreateVolumeOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    return shader


class MaterialVisuals:
    def __init__(self,stage,targets,profiles):
        self.stage,self.targets=stage,targets
        self.cavities={name:Cavity(table) for name,table in profiles.items()}
        self.samples=VisualSamples(); self.last={}; self.sampled={}; self.looks={}; self.geometry={}; self.wet_looks={}; self.water_mdls={}
        for name in targets:
            self.looks[name]=_material(stage,'/World/Experiment/MaterialLooks/Contents_'+name)
            self.wet_looks[name]=_material(stage,'/World/Experiment/MaterialLooks/WetSurface_'+name)
            self.water_mdls[name]=(
                _water_mdl(stage,self.looks[name][0],.035),
                _water_mdl(stage,self.wet_looks[name][0],.025))
            wet=self.wet_looks[name][1]
            # Suspended solids change scattering, not the microscopic
            # roughness of the water-air interface. Keep its highlight broad
            # enough for the soft laboratory lights, with no emissive lift.
            wet.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.075)
            wet.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(.12)
            wet.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(.06)
        self.pellet_look=_material(stage,'/World/Experiment/MaterialLooks/PackedSediment')
        mat,shader=self.pellet_look
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.46,.27,.085))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.52)
        shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(1.)

    def _write_mesh(self,path,geometry,material,visible,time_code,wet_material=None):
        mesh=UsdGeom.Mesh.Define(self.stage,path)
        if path.endswith('/MaterialPellet'): UsdGeom.Xformable(mesh).ClearXformOpOrder()
        prim=mesh.GetPrim(); UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar('enableFastRefractionShadow',
            Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        self.samples.set(mesh.CreateVisibilityAttr(), 'inherited' if visible else 'invisible',time_code)
        if not visible:return
        points,faces,normals,n,height=geometry
        if wet_material is not None:
            binding=UsdShade.MaterialBindingAPI(prim)
            subset=binding.CreateMaterialBindSubset('WetSurface',list(geometry.meniscus_faces))
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(wet_material)
            self.samples.set(subset.GetIndicesAttr(),list(geometry.meniscus_faces),time_code)
        values=[(mesh.CreatePointsAttr(),[Gf.Vec3f(*p) for p in points]),
                (mesh.CreateFaceVertexCountsAttr(),[len(f) for f in faces]),
                (mesh.CreateFaceVertexIndicesAttr(),[i for f in faces for i in f]),
                (mesh.CreateNormalsAttr(),[Gf.Vec3f(*p) for p in normals]),
                (mesh.CreateExtentAttr(),[Gf.Vec3f(*points.min(axis=0)),Gf.Vec3f(*points.max(axis=0))])]
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        for attr,value in values:self.samples.set(attr,value,time_code)
        self.samples.set(prim.CreateAttribute('material:surfaceUpLocal',Sdf.ValueTypeNames.Float3),Gf.Vec3f(*n),time_code)
        self.samples.set(prim.CreateAttribute('material:surfacePlaneM',Sdf.ValueTypeNames.Double),float(height),time_code)

    def apply(self,process,time_code=None):
        cache=UsdGeom.XformCache()
        reference=max(1e-9,float(process.p.get('initial_solids_g_ml',.012)))
        for name,(path,kind) in self.targets.items():
            contents=process.tip if name=='pipettor' else process.contents(name)
            matrix=np.asarray(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path)))
            up=matrix[:3,2].copy();up/=np.linalg.norm(up)
            key=(float(contents.carrier_ml),float(contents.suspended_g),float(contents.pellet_g),
                 *np.round(up,3))
            first_sample=time_code is not None and (name not in self.sampled or self.sampled[name][0]!=key)
            previous=self.last.get(name)
            changed=previous!=key
            fill_changed=previous is None or previous[0]!=key[0] or previous[3:]!=key[3:]
            pellet_changed=previous is None or previous[2]!=key[2]
            if not changed and not first_sample:continue
            liquid,surface=self.looks[name]
            concentration=contents.suspended_g/max(contents.carrier_ml,1e-12)
            turbidity=float(np.clip(concentration/reference,0,1))**.55
            clear=np.array([.36,.65,.72]);cloudy=np.array([.53,.38,.18])
            color=clear*(1-turbidity)+cloudy*turbidity
            for field,typ,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),
                                   ('roughness',Sdf.ValueTypeNames.Float,.12+.04*turbidity),
                                   ('opacity',Sdf.ValueTypeNames.Float,.34+.48*turbidity)]:
                self.samples.set(surface.CreateInput(field,typ).GetAttr(),value,time_code)
            wet_material,wet_surface=self.wet_looks[name]
            wet_color=np.array([.40,.65,.70])*(1-turbidity)+np.array([.60,.46,.25])*turbidity
            for field,typ,value in [
                    ('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*wet_color)),
                    ('opacity',Sdf.ValueTypeNames.Float,.26+.44*turbidity)]:
                self.samples.set(wet_surface.CreateInput(field,typ).GetAttr(),value,time_code)
            # Cloudiness comes from interior scattering, never increased
            # boundary roughness or alpha cutouts. Both subsets describe the
            # same liquid interior so entry direction cannot change density.
            density_fraction=float(np.clip(concentration/reference,0.,2.))
            # Teaching optical estimate: ~2.7 mm mean free path at full turbidity.
            # This is not a measured chemical calibration.
            depth_m=.001
            absorption=np.array([.10,.03,.01])+density_fraction*np.array([4.,7.,14.])
            transmission=np.exp(-absorption*depth_m)
            scatter=density_fraction*np.array([.45,.42,.30])
            scene_depth=depth_m/max(float(UsdGeom.GetStageMetersPerUnit(self.stage)),1e-12)
            for mdl in self.water_mdls[name]:
                for field,typ,value in [
                        ('specular_transmission_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*transmission)),
                        ('specular_transmission_scattering_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*scatter)),
                        ('specular_transmission_scattering_depth',Sdf.ValueTypeNames.Float,scene_depth)]:
                    self.samples.set(mdl.CreateInput(field,typ).GetAttr(),value,time_code)
            filled=contents.carrier_ml>1e-8
            if fill_changed:
                self.geometry[(name,'fill')]=self.cavities[name].mesh(contents.carrier_ml,up) if filled else None
            if fill_changed or first_sample:
                self._write_mesh(path+'/MaterialFill',self.geometry[(name,'fill')],liquid,filled,time_code,wet_material)
            if kind=='tube':
                # Teaching estimate for wet packed sediment, not a measured
                # biological density. Geometry is matched to the real cavity.
                pellet_ml=max(0.,contents.pellet_g)/.65
                has_pellet=pellet_ml>1e-7
                if pellet_changed:
                    self.geometry[(name,'pellet')]=self.cavities[name].mesh(pellet_ml,meniscus_m=-.00028) if has_pellet else None
                if pellet_changed or first_sample:
                    self._write_mesh(path+'/MaterialPellet',self.geometry[(name,'pellet')],self.pellet_look[0],has_pellet,time_code)
            self.last[name]=key
            if time_code is not None:self.sampled[name]=(key,float(time_code))


def _contents_name(path):
    if '/Tube1/' in path or path.endswith('/Tube1'):return 'tube_1'
    if '/Tube2/' in path or path.endswith('/Tube2'):return 'tube_2'
    if '/WasteTube' in path:return 'waste'
    raise ValueError('Dispense receiver must be a task tube body or waste vessel')


def _swept_mesh(centers,radii,flat_thickness=None):
    centers=np.asarray(centers,float);angles=np.arange(16)*math.tau/16
    points=[];normals=[]
    for i,center in enumerate(centers):
        tangent=centers[min(i+1,len(centers)-1)]-centers[max(0,i-1)]
        tangent/=max(np.linalg.norm(tangent),1e-12)
        x=np.cross(tangent,[0.,0.,1.])
        if np.linalg.norm(x)<1e-8:x=np.cross(tangent,[1.,0.,0.])
        x/=np.linalg.norm(x);y=np.cross(tangent,x)
        rx=float(radii[i]);ry=rx if flat_thickness is None else float(flat_thickness)
        for angle in angles:
            points.append(center+x*(rx*math.cos(angle))+y*(ry*math.sin(angle)))
            normal=x*(math.cos(angle)/rx)+y*(math.sin(angle)/ry)
            normals.append(normal/np.linalg.norm(normal))
    faces=[[i*16+j,i*16+(j+1)%16,(i+1)*16+(j+1)%16,(i+1)*16+j]
           for i in range(len(centers)-1) for j in range(16)]
    faces.extend([list(reversed(range(16))),list(range((len(centers)-1)*16,len(centers)*16))])
    return np.asarray(points),faces,np.asarray(normals)


class TransferVisuals:
    def __init__(self,stage):
        self.stage=stage;self.samples=VisualSamples();self.cavities={};self.last={}
        self.root='/World/Experiment/TransferVisuals'
        root=UsdGeom.Xform.Define(stage,self.root)
        root.SetResetXformStack(True)  # Mesh points are world-space coordinates.
        root.GetPrim().CreateAttribute('transfer:scope',Sdf.ValueTypeNames.String).Set(
            'kinematic in-flight visualization only; material accounted in ProcessModel')
        self.meshes={}
        for name in ('DispenseStream','WallFilm'):
            mesh=UsdGeom.Mesh.Define(stage,self.root+'/'+name)
            mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('enableFastRefractionShadow',
                Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
            self.meshes[name]=mesh
        self.hide()

    def hide(self,timecode=None):
        for mesh in self.meshes.values():
            self.samples.set(mesh.CreateVisibilityAttr(),'invisible',timecode)
        self.last={'mode':'hidden'}
        return self.last

    def _write(self,name,centers,radii,material,timecode,flat_thickness=None):
        mesh=self.meshes[name]
        points,faces,normals=_swept_mesh(centers,radii,flat_thickness)
        face_normals=[normals[index] for face in faces[:-2] for index in face]
        for face in faces[-2:]:
            normal=np.cross(points[face[1]]-points[face[0]],points[face[2]]-points[face[0]])
            normal/=max(np.linalg.norm(normal),1e-15)
            face_normals.extend([normal]*len(face))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        self.samples.set(mesh.CreateVisibilityAttr(),'inherited',timecode)
        for attr,value in [
                (mesh.CreatePointsAttr(),[Gf.Vec3f(*p) for p in points]),
                (mesh.CreateFaceVertexCountsAttr(),[len(face) for face in faces]),
                (mesh.CreateFaceVertexIndicesAttr(),[i for face in faces for i in face]),
                (mesh.CreateNormalsAttr(),[Gf.Vec3f(*n) for n in face_normals]),
                (mesh.CreateExtentAttr(),[Gf.Vec3f(*points.min(0)),Gf.Vec3f(*points.max(0))])]:
            self.samples.set(attr,value,timecode)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

    def update(self,outlet,destprim,profile,process,timecode=None,*,flow_ml_s=1.25,radius_m=.0006):
        """Update during dispensing; destprim is the actual receiver body.

        Call after the robot/outlet pose and liquid state update, before capture.
        Pass its measured material profile, and hide() after dispensing stops.
        flow_ml_s only controls the thin visual jet, never ProcessModel state.
        """
        if process.tip.carrier_ml<=1e-9 or flow_ml_s<=0:return self.hide(timecode)
        if not .0005<=radius_m<=.0007:raise ValueError('Dispense radius must be 0.5 to 0.7 mm')
        if isinstance(destprim,str):destprim=self.stage.GetPrimAtPath(destprim)
        if hasattr(destprim,'GetPrim'):destprim=destprim.GetPrim()
        if not destprim:raise ValueError('Missing dispense receiver')
        path=str(destprim.GetPath());name=_contents_name(path)
        if path not in self.cavities:self.cavities[path]=Cavity(profile)
        cavity=self.cavities[path]
        world=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(destprim)).T
        inverse=np.linalg.inv(world);origin=(inverse@np.r_[outlet,1.])[:3]
        gravity=inverse[:3,:3]@np.array([0.,0.,-1.])
        up=world[2,:3].copy();up/=np.linalg.norm(up)
        volume=float(process.contents(name).carrier_ml)
        if volume>1e-8:n,height=cavity.plane(volume,up)
        else:n,height=np.array([0.,0.,1.]),float(cavity.z[0]+.0001)
        denominator=float(n@gravity)
        if denominator>=-1e-8:return self.hide(timecode)
        distance=float((height-n@origin)/denominator)
        if distance<=.0004:return self.hide(timecode)  # Outlet immersed: no free jet.
        # Validate the entry, including an outlet just above the mouth.
        entry=origin.copy()
        if entry[2]>cavity.z[-1]:
            t=(cavity.z[-1]-entry[2])/gravity[2]
            if t<0:return self.hide(timecode)
            entry+=gravity*t
        entry_r=float(np.interp(entry[2],cavity.z,cavity.radius))
        gap=entry_r-float(np.linalg.norm(entry[:2]))
        if gap<-.0001:return self.hide(timecode)
        distances=np.linspace(0.,distance,97)
        ray=origin+distances[:,None]*gravity
        inside_height=(ray[:,2]>=cavity.z[0])&(ray[:,2]<=cavity.z[-1])
        clearance=np.interp(ray[:,2],cavity.z,cavity.radius)-np.linalg.norm(ray[:,:2],axis=1)-radius_m
        hits=np.flatnonzero(inside_height&(clearance<=0))
        wall_hit=bool(len(hits))
        contact=origin+gravity*distance
        if wall_hit:
            i=int(hits[0]);lo=distances[max(0,i-1)];hi=distances[i]
            for _ in range(20):
                mid=(lo+hi)*.5;p=origin+gravity*mid
                margin=float(np.interp(p[2],cavity.z,cavity.radius)-np.linalg.norm(p[:2])-radius_m)
                if margin>0:lo=mid
                else:hi=mid
            distance=(lo+hi)*.5;contact=origin+gravity*distance
        # Reuse the currently charged tip's true water MDL/contents material.
        material=UsdShade.Material.Get(self.stage,'/World/Experiment/MaterialLooks/WetSurface_pipettor')
        if not material:raise RuntimeError('Initialize MaterialState before TransferVisuals')
        self.samples.set(self.meshes['DispenseStream'].CreateVisibilityAttr(),'invisible',timecode)
        self.samples.set(self.meshes['WallFilm'].CreateVisibilityAttr(),'invisible',timecode)
        start=np.asarray(outlet,float);end=(world@np.r_[contact,1.])[:3]
        if distance>.0005:
            lengths=np.linspace(0.,distance,14)
            centers=start+lengths[:,None]*np.array([0.,0.,-1.])
            speed0=flow_ml_s*1e-6/(math.pi*radius_m**2)
            speeds=np.sqrt(speed0**2+2*9.81*lengths)
            radii=radius_m*np.sqrt(speed0/speeds)
            self._write('DispenseStream',centers,radii,material,timecode)
        if wall_hit and np.linalg.norm(contact[:2])>1e-6:
            radial=contact[:2]/np.linalg.norm(contact[:2])
            zs=np.linspace(contact[2],max(cavity.z[0]+.0002,contact[2]-.006),9)
            local=[]
            for z in zs:
                r=max(0.,float(np.interp(z,cavity.z,cavity.radius))-.00016)
                point=np.r_[radial*r,z]
                if n@point<=height+.00015:break
                local.append(point)
            if len(local)>1:
                centers=(np.c_[local,np.ones(len(local))]@world.T)[:,:3]
                self._write('WallFilm',centers,np.full(len(local),.0007),material,timecode,flat_thickness=.00014)
        self.last={'mode':'wall_film' if distance<=.0005 and wall_hit else 'stream_to_wall' if wall_hit else 'stream_to_liquid',
                   'start_world_m':start.tolist(),'end_world_m':end.tolist(),
                   'stream_length_m':max(0.,distance),'outlet_radius_m':radius_m,
                   'flow_ml_s':float(flow_ml_s),'destination':name}
        return self.last
