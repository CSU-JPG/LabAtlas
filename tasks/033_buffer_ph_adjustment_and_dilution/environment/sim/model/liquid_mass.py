from pathlib import Path
"""Conservative inventory mass coupled to native rigid-body mass properties.

Co-moving homogeneous loads in calibrated upright cavities, not CFD: no slosh, jet
momentum or mixing/temperature density changes. Mass travels with each transfer.
"""
from types import SimpleNamespace
import numpy as np
from .liquid_surface import CavityProfile, _quadrature


def parallel_axis(displacement):
    d = np.asarray(displacement, float)
    return (d @ d)*np.eye(3)-np.outer(d,d)


def combine_properties(dry, liquid_mass, center, inertia_per_kg):
    """Combine central inertia tensors using the parallel-axis theorem."""
    md,cd,idry = dry
    ml = float(liquid_mass)
    if not np.isfinite(ml) or ml < 0: raise ValueError('Invalid liquid mass')
    if ml == 0: return md,cd.copy(),idry.copy()
    total = md+ml
    com = (md*cd+ml*center)/total
    inertia = (idry+md*parallel_axis(cd-com)+ml*inertia_per_kg
               +ml*parallel_axis(center-com))
    return total,com,(inertia+inertia.T)*.5


def cavity_moments(cavity, volume_ml, normal=(0.,0.,1.), order=24):
    """COM and central inertia per kg, in the body frame.

    Exact circular-segment moments in x/y, Gauss integration along z, with
    calibrated segment-volume weights. No render-only wall inset is used.
    """
    n = cavity.unit(normal)
    height = cavity.surface_height(volume_ml,n)
    if volume_ml == 0: return np.zeros(3),np.zeros((3,3))
    horizontal,nz = float(np.linalg.norm(n[:2])),float(n[2])
    cuts = [cavity.z0,cavity.z1]
    if horizontal < 1e-10:
        cuts.append(np.clip(height/nz,cavity.z0,cavity.z1))
    else:
        intercept = cavity.r0-cavity.slope*cavity.z0
        for sign in (-1.,1.):
            denom = nz+sign*horizontal*cavity.slope
            crossing = np.divide(height-sign*horizontal*intercept,denom,
                                 out=cavity.z0.copy(),where=np.abs(denom)>1e-14)
            cuts.append(np.clip(crossing,cavity.z0,cavity.z1))
    knots = np.sort(np.stack(cuts),axis=0)
    lo,hi = knots[:-1].reshape(-1),knots[1:].reshape(-1)
    segment = np.tile(np.arange(len(cavity.z0)),len(knots)-1)
    x,w = _quadrature(order)
    z = (lo[:,None]+hi[:,None])/2+(hi-lo)[:,None]*x[None,:]/2
    r = cavity.r0[segment,None]+cavity.slope[segment,None]*(z-cavity.z0[segment,None])
    if horizontal < 1e-10:
        q = np.where(nz*z<=height,1.,-1.)
    else:
        q = np.clip(np.divide(height-nz*z,horizontal*r,
                              out=np.zeros_like(z),where=r>0),-1.,1.)
    s = np.sqrt(np.maximum(0.,1.-q*q))
    arc = np.arcsin(q)+np.pi/2
    area = r*r*(arc+q*s)
    first_x = -2./3*r**3*s**3
    second_x = r**4/4*(arc-q*s*(1.-2*q*q))
    second_y = r**4/12*(3*arc+q*s*(5.-2*q*q))
    weight = w[None,:]*(hi-lo)[:,None]/2*cavity.scale[segment,None]
    integrate = lambda a:float(np.sum(a*weight))
    volume = integrate(area)
    if volume <= 0: raise ValueError('Positive inventory has zero cavity volume')
    center = np.array([integrate(first_x),0.,integrate(z*area)])/volume
    second = np.array([[integrate(second_x),0.,integrate(z*first_x)],
                       [0.,integrate(second_y),0.],
                       [integrate(z*first_x),0.,integrate(z*z*area)]])/volume
    covariance = second-np.outer(center,center)
    inertia = np.trace(covariance)*np.eye(3)-covariance
    u = np.r_[n[:2]/horizontal,0.] if horizontal>=1e-10 else np.array([1.,0.,0.])
    basis = np.column_stack([u,[-u[1],u[0],0.],[0.,0.,1.]])
    return basis@center,basis@inertia@basis.T


def _attribute(prim,name,default=None):
    a = prim.GetAttribute(name)
    value = a.Get() if a else None
    return default if value is None else value


class LiquidMassModel:
    """One model per stopped-stage -> native-view lifecycle; no global cache."""
    def __init__(self,stage,metadata,states):
        from pxr import UsdGeom,Gf,Sdf
        from scipy.spatial.transform import Rotation
        self.stage,self.metadata,self.states = stage,metadata,states
        self.views = None
        self.entries,self.applied,self.shapes = {},{},{}
        self.principal_axes = {}
        self.write_counts = {}
        for name in states:
            item = metadata['objects'][name]
            path,view_name = item['body'],name
            prim=stage.GetPrimAtPath(path)
            if name=='Dispenser':
                z0,z1,r=.048,.061,.0068
                cavity=CavityProfile([[z0,0.,r],[z1,np.pi*r*r*(z1-z0)*1e6,r]])
                basis='028 actual cartridge bore; nozzle dead-volume approximation'
            else:
                cavity=CavityProfile(_attribute(prim,item['prefix']+':levelVolume'))
                basis='asset calibrated upright cavity; co-moving rigid load approximation'
            # Task-owned immutable dry overrides survive frozen save/reload.
            # Shared instrument assets are never modified.
            def dry_attr(key,source,value_type):
                attr = 'buffer:dry'+key
                value = _attribute(prim,attr)
                if value is None:
                    value = _attribute(prim,source)
                    if key=='PrincipalAxes' and not prim.GetAttribute(source).HasAuthoredValueOpinion():
                        # USD's zero-quaternion schema fallback is unspecified.
                        # These assets author diagonal inertia; absent axes use
                        # the prim frame (verified against native 028 readback).
                        value=Gf.Quatf(1.)
                    if value is None: raise ValueError('Missing dry '+source+': '+name)
                    prim.CreateAttribute(attr,value_type).Set(value)
                return value
            mass = float(dry_attr('MassKg','physics:mass',Sdf.ValueTypeNames.Double))
            com = np.array(dry_attr('CenterOfMass','physics:centerOfMass',Sdf.ValueTypeNames.Double3),float)
            diagonal = np.array(dry_attr('DiagonalInertia','physics:diagonalInertia',Sdf.ValueTypeNames.Double3),float)
            axes = dry_attr('PrincipalAxes','physics:principalAxes',Sdf.ValueTypeNames.Quatf)
            rotation = Rotation.from_quat([*axes.GetImaginary(),axes.GetReal()]).as_matrix()
            inertia = rotation@np.diag(diagonal)@rotation.T
            if mass<=0 or not np.isfinite(np.r_[mass,com,diagonal]).all() or np.any(diagonal<=0):
                raise ValueError('Invalid dry mass properties: '+name)
            world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim),float)
            if not np.allclose(world[:3,:3]@world[:3,:3].T,np.eye(3),atol=1e-5):
                raise ValueError('Liquid mass requires unscaled rigid bodies: '+name)
            self.entries[name] = dict(path=path,view_name=view_name,cavity=cavity,
                                      dry=(mass,com,inertia),basis=basis)

    def _normal(self,entry):
        # Co-moving rigid load approximation. Visual free surfaces are separate.
        # Rebuilding a live PhysX mass frame from every orientation update injects
        # contact disturbances; only actual inventory changes update the load.
        return np.array([0.,0.,1.])

    def properties(self,name):
        state,entry = self.states[name],self.entries[name]
        if state.volume_ml<0 or state.liquid_mass_kg<0 or not np.isfinite([state.volume_ml,state.liquid_mass_kg]).all():
            raise ValueError('Invalid liquid inventory: '+name)
        if state.volume_ml==0:
            if state.liquid_mass_kg>1e-12: raise ValueError('Mass without volume: '+name)
            return combine_properties(entry['dry'],0.,np.zeros(3),np.zeros((3,3)))
        if state.liquid_mass_kg<=0: raise ValueError('Liquid volume without mass: '+name)
        n = self._normal(entry)
        signature = (state.volume_ml,*n)
        cached = self.shapes.get(name)
        if cached is None or cached[0][0]!=signature[0] or np.linalg.norm(np.asarray(cached[0][1:])-n)>1e-7:
            center,inertia = cavity_moments(entry['cavity'],state.volume_ml,n)
            self.shapes[name] = (signature,center,inertia)
        else: _,center,inertia=cached
        return combine_properties(entry['dry'],state.liquid_mass_kg,center,inertia)

    def author_initial(self):
        """Only before physics views exist: the first PhysX step is loaded."""
        from pxr import UsdPhysics,Gf
        from scipy.spatial.transform import Rotation
        if self.views is not None: raise RuntimeError('Cannot author mass on live model')
        for name,entry in self.entries.items():
            mass,com,inertia = self.properties(name)
            diagonal,axes = np.linalg.eigh(inertia)
            if np.linalg.det(axes)<0: axes[:,0]*=-1
            q = Rotation.from_matrix(axes).as_quat()
            api = UsdPhysics.MassAPI.Apply(self.stage.GetPrimAtPath(entry['path']))
            api.CreateMassAttr(float(mass))
            api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,com)))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,diagonal)))
            api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))

    def bind(self,views,states):
        missing = {e['view_name'] for e in self.entries.values()}-views.keys()
        if missing: raise RuntimeError('Missing native liquid mass bodies: '+str(sorted(missing)))
        self.views,self.states = views,states
        self.applied.clear();self.principal_axes.clear()
        array=lambda a:np.asarray(a.numpy() if hasattr(a,'numpy') else a,float)
        for name,entry in self.entries.items():
            view=views[entry['view_name']]
            com,axes=view.get_coms();axes=array(axes)[0]
            self.principal_axes[name]=axes/np.linalg.norm(axes)
            # Tensor API returns inertia in the actor frame, not the principal frame.
            native_inertia=array(view.get_inertias())[0].reshape(3,3)
            self.applied[name]=np.r_[array(view.get_masses()).ravel()[0],array(com)[0],native_inertia.ravel()]
            self.write_counts[name]={'mass':0,'com':0,'inertia':0}
        self.update()

    def update(self):
        """Only physical property changes, without writing body pose/velocity.

        Isaac/PhysX 110 tensor set_inertias diagonalizes a full tensor and its
        resulting COM-axis quaternion can accumulate transform drift if written
        every frame. Give it an already diagonal tensor (identity principal
        axes), then explicitly set a normalized principal frame. The returned
        full body-frame inertia is unchanged. Static native noise below 0.1 um
        COM / 1 ppm inertia does not justify another mass-frame conversion.
        """
        from scipy.spatial.transform import Rotation
        if self.views is None: raise RuntimeError('Liquid mass model has no native views')
        pending=[]
        for name,entry in self.entries.items():
            mass,com,inertia=self.properties(name)
            previous=self.applied[name]
            mass_changed=np.float32(mass)!=np.float32(previous[0])
            com_changed=np.linalg.norm(com-previous[1:4])>1e-7
            # Frobenius norm bound, relative to the last actually applied tensor.
            inertia_changed=(np.linalg.norm(inertia-previous[4:].reshape(3,3))
                             > max(1e-12,1e-6*np.linalg.norm(previous[4:])))
            if not (mass_changed or com_changed or inertia_changed):continue
            axes=self.principal_axes[name]
            diagonal=None
            if inertia_changed:
                diagonal,frame=np.linalg.eigh((inertia+inertia.T)*.5)
                if diagonal.min()<=0:raise ValueError('Non-positive loaded inertia: '+name)
                if np.linalg.det(frame)<0:frame[:,0]*=-1
                axes=np.roll(Rotation.from_matrix(frame).as_quat(),1)
                axes/=np.linalg.norm(axes)
            pending.append((name,entry,mass,com,inertia,axes,diagonal,
                            mass_changed,com_changed,inertia_changed))
        for name,entry,mass,com,inertia,axes,diagonal,mc,cc,ic in pending:
            view=self.views[entry['view_name']]
            applied=self.applied[name].copy()
            if mc:
                view.set_masses([mass]);applied[0]=mass
                self.write_counts[name]['mass']+=1
            if ic:
                # set_inertias uses prim-frame coordinates and recomputes axes.
                # A diagonal input avoids its non-unit eigensolver quaternion.
                view.set_inertias(np.diag(diagonal).reshape(1,9))
                self.write_counts[name]['inertia']+=1
                applied[4:]=inertia.ravel()
            if cc or ic:
                view.set_coms(positions=[com.tolist()],orientations=[axes.tolist()])
                applied[1:4]=com
                self.principal_axes[name]=axes.copy()
                self.write_counts[name]['com']+=1
            # Mass-property setters do not wake sleeping PhysX actors. A changed
            # load must re-enter the solver so support forces and normalized
            # dynamic transforms are recomputed on the next physical step.
            view._physics_rigid_body_view.wake_up()
            self.applied[name]=applied

    def readback(self):
        out = {}
        for name,entry in self.entries.items():
            mass,com,inertia = self.properties(name)
            row = dict(dry_mass_kg=entry['dry'][0],liquid_mass_kg=self.states[name].liquid_mass_kg,
                       expected_mass_kg=mass,expected_com_local_m=com.tolist(),
                       expected_inertia_kg_m2=inertia.tolist(),basis=entry['basis'])
            if self.views is not None:
                view = self.views[entry['view_name']]
                array=lambda a:np.asarray(a.numpy() if hasattr(a,'numpy') else a,float)
                row.update(native_mass_kg=float(array(view.get_masses()).ravel()[0]),
                           native_com_local_m=array(view.get_coms()[0])[0].tolist(),
                           native_inertia_body_frame_kg_m2=array(view.get_inertias())[0].reshape(3,3).tolist(),
                           native_com_axes_wxyz=array(view.get_coms()[1])[0].tolist())
                from scipy.spatial.transform import Rotation
                rotation=Rotation.from_quat(np.roll(row['native_com_axes_wxyz'],-1)).as_matrix()
                row['native_inertia_com_frame_kg_m2']=(rotation.T@np.asarray(row['native_inertia_body_frame_kg_m2'])@rotation).tolist()
            out[name]=row
        return out


def prepare_initial_mass(stage,metadata,views,parameters):
    from pxr import Sdf,Gf
    from scipy.spatial.transform import Rotation
    import json
    profile=np.asarray(json.loads(Path(__file__).with_name('flask_geometry.json').read_text())['inner_profile'][1:],float)
    dv=np.pi*np.diff(profile[:,0])*(profile[:-1,1]**2+profile[:-1,1]*profile[1:,1]+profile[1:,1]**2)/3*1e6
    table=np.column_stack([profile[:,0],np.r_[0.,np.cumsum(dv)],profile[:,1]])
    stage.GetPrimAtPath(metadata['objects']['Flask']['body']).CreateAttribute('flask:levelVolume',Sdf.ValueTypeNames.Float3Array).Set([Gf.Vec3f(*map(float,row)) for row in table])
    prefixes={'Beaker':'beaker','Flask':'flask','WashBottle':'washbottle','Dispenser':'dispenser'}
    meta={'objects':{n:dict(metadata['objects'][n],prefix=pre) for n,pre in prefixes.items()}}
    volumes={'Beaker':parameters['initial_volume_ml'],'Flask':0.,'WashBottle':parameters['initial_water_ml'],'Dispenser':1.}
    density=parameters['liquid_density_kg_m3']
    states={n:SimpleNamespace(volume_ml=v,liquid_mass_kg=v*1e-6*density) for n,v in volumes.items()}
    for name in states:
        view=views[name];prim=stage.GetPrimAtPath(meta['objects'][name]['body'])
        mass=float(view.get_masses().numpy()[0]);coms,quats=view.get_coms();center=coms.numpy()[0]
        inertia=view.get_inertias().numpy()[0].reshape(3,3)
        diagonal,axes=np.linalg.eigh((inertia+inertia.T)*.5)
        if np.linalg.det(axes)<0:axes[:,0]*=-1
        q=Rotation.from_matrix(axes).as_quat()
        for key,typ,value in [('MassKg',Sdf.ValueTypeNames.Double,mass),('CenterOfMass',Sdf.ValueTypeNames.Double3,Gf.Vec3d(*map(float,center))),('DiagonalInertia',Sdf.ValueTypeNames.Double3,Gf.Vec3d(*map(float,diagonal))),('PrincipalAxes',Sdf.ValueTypeNames.Quatf,Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))]:
            prim.CreateAttribute('buffer:dry'+key,typ).Set(value)
    model=LiquidMassModel(stage,meta,states);model.bind(views,states);return model

def sync_inventory(model,process,density):
    for name,field in [('Beaker','beaker_ml'),('Flask','flask_ml'),('WashBottle','water_ml'),('Dispenser','reagent_ml')]:
        state=model.states[name];state.volume_ml=float(getattr(process,field));state.liquid_mass_kg=state.volume_ml*1e-6*density
    model.update()
