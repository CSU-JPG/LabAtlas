"""Conservative inventory mass coupled to native rigid-body mass properties.

Quasi-static homogeneous loads in calibrated cavities, not CFD: no slosh, jet
momentum or mixing/temperature density changes. Mass travels with each transfer.
"""
from itertools import permutations, product
from types import SimpleNamespace
import numpy as np
from .liquid_surface import CavityProfile, _quadrature


def _proper_permutations():
    choices = []
    for perm in permutations(range(3)):
        for signs in product((1., -1.), repeat=3):
            matrix = np.eye(3)[:, perm] * np.asarray(signs)
            if np.linalg.det(matrix) > 0:
                choices.append((np.asarray(perm), matrix))
    return tuple(choices)


_CHOICES = _proper_permutations()
_EPS = np.finfo(float).eps


def continuous_principal_frame(inertia, reference=None):
    """Return diagonal moments and a right-handed body-frame basis.

    ``frame @ diag(moments) @ frame.T`` reconstructs ``inertia`` to floating
    point precision. ``reference`` is the previous proper orthogonal basis;
    identity is used for first authoring. No inertia smoothing or eigenvalue
    clamping is performed. Matching chooses the smallest SO(3) rotation, not
    quaternion component distance (q and -q describe the same rotation).
    """
    tensor = np.asarray(inertia, dtype=float)
    previous = np.eye(3) if reference is None else np.asarray(reference, dtype=float)
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError('Expected a finite 3x3 inertia')
    scale = float(np.linalg.norm(tensor))
    if scale <= 0 or np.linalg.norm(tensor-tensor.T) > 64*_EPS*scale:
        raise ValueError('Inertia must be symmetric and positive definite')
    if (previous.shape != (3, 3) or not np.isfinite(previous).all()
            or not np.allclose(previous.T@previous, np.eye(3), rtol=0, atol=1e-10)
            or np.linalg.det(previous) <= 0):
        raise ValueError('Reference must be a proper orthogonal frame')
    tensor = (tensor+tensor.T)*.5
    values, vectors = np.linalg.eigh(tensor)
    if values.min() <= 0:
        raise ValueError('Inertia must be positive definite')
    if np.linalg.det(vectors) < 0:
        vectors[:, 0] *= -1

    # A cluster's entire eigenvalue range must fit roundoff, not just each
    # adjacent gap. Never merge physically distinct near-degenerate moments.
    tolerance = 8*_EPS*float(values.max())
    groups = []
    start = 0
    for stop in range(1, 4):
        if stop == 3 or values[stop]-values[start] > tolerance:
            if stop-start > 1:
                groups.append(set(range(start, stop)))
            start = stop

    best_score, best_values, best_frame = -np.inf, None, None
    for perm, change in _CHOICES:
        frame = vectors@change
        for group in groups:
            columns = [j for j in range(3) if int(perm[j]) in group]
            a, b = frame[:, columns], previous[:, columns]
            u, _, vt = np.linalg.svd(a.T@b)
            correction = np.eye(len(columns))
            correction[-1, -1] = 1. if np.linalg.det(u@vt) > 0 else -1.
            frame[:, columns] = a@u@correction@vt
        score = float(np.sum(previous*frame))
        if score > best_score:
            best_score, best_values, best_frame = score, values[perm].copy(), frame

    # This also guards accidental rotations across distinct eigenspaces.
    reconstructed = best_frame@np.diag(best_values)@best_frame.T
    if (np.linalg.norm(reconstructed-tensor) > 64*_EPS*scale
            or np.linalg.det(best_frame) <= 0
            or not np.allclose(best_frame.T@best_frame, np.eye(3), rtol=0, atol=1e-12)):
        raise ArithmeticError('Principal frame did not preserve the inertia')
    return best_values, best_frame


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


def tip_cavity():
    # Inner shell rings from 032/.source/build_blender.py, also used by visuals.
    z = np.array([0.,.012,.040,.070,.105,.120])
    r = np.array([.0008,.0016,.0036,.0061,.0084,.0088])
    dv = np.pi*np.diff(z)*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2)/3*1e6
    return CavityProfile(np.column_stack([z,np.r_[0.,np.cumsum(dv)],r]))


def _attribute(prim,name,default=None):
    a = prim.GetAttribute(name)
    value = a.Get() if a else None
    return default if value is None else value


def initial_density(stage,item):
    prim = stage.GetPrimAtPath(item['body'])
    density = _attribute(prim,'bottle:liquidDensityAssumptionKgM3')
    if density is None and item.get('role')=='wash_bottle':
        empty = _attribute(prim,'washbottle:emptyMassKg')
        full = _attribute(prim,'washbottle:filledMassKg250ml')
        if empty is not None and full is not None:
            density = (float(full)-float(empty))/.00025
    # Aqueous-reagent engineering assumption when the asset specifies no density.
    density = float(1000. if density is None else density)
    if not np.isfinite(density) or density<=0: raise ValueError('Invalid initial density')
    return density


def initialize_inventory_mass(stage,metadata,states):
    for name,state in states.items():
        item = metadata['objects'].get(name)
        state.liquid_mass_kg = (state.volume_ml*1e-6*initial_density(stage,item)
                                if item is not None else 0.)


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
        self.articulation_paths = set()
        clamped_reservoirs = frozenset(metadata.get("clamped_liquid_reservoirs", ()))
        for name in states:
            if name=='PipetteLiquid':
                path = metadata['objects']['Pipettor']['path']+'/Pipettor/Tip'
                view_name,cavity = 'PipettorTip',tip_cavity()
                basis = '032 inner tip shell; trapped homogeneous liquid approximation'
            else:
                item = metadata['objects'][name]
                path,view_name = item['body'],name
                prim = stage.GetPrimAtPath(path)
                if name=='Indicator':
                    # 028 spec/build: cartridge bore z=.048..061, r=.0068.
                    # Nozzle/feed-cone dead volume is not calibrated.
                    z0,z1,r = .048,.061,.0068
                    cavity = CavityProfile([[z0,0.,r],[z1,np.pi*r*r*(z1-z0)*1e6,r]])
                    basis = '028 cartridge bore; nozzle dead-volume approximation'
                else:
                    table = _attribute(prim,item.get('prefix','liquid')+':levelVolume')
                    if table is None: raise ValueError('Missing liquid mass cavity: '+name)
                    cavity = CavityProfile(table)
                    basis = 'asset calibrated cavity; static gravity free surface'
            prim = stage.GetPrimAtPath(path)
            # Task-owned immutable dry overrides survive frozen save/reload.
            # Shared instrument assets are never modified.
            def dry_attr(key,source,value_type):
                attr = 'titration:dry'+key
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
                                      dry=(mass,com,inertia),basis=basis,clamped=name in clamped_reservoirs)

    def _normal(self,entry):
        if self.views is None:
            from pxr import UsdGeom
            prim = self.stage.GetPrimAtPath(entry['path'])
            n = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim),float)[:3,2]
        else:
            from scipy.spatial.transform import Rotation
            q = self.views[entry['view_name']].get_world_poses()[1]
            q = np.asarray(q.numpy() if hasattr(q,'numpy') else q,float)[0]
            n = Rotation.from_quat(np.roll(q,-1)).as_matrix()[2,:]
        return n/np.linalg.norm(n)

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
        if cached is None or cached[0]!=signature:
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
            diagonal,axes = continuous_principal_frame(inertia)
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
        # Native link membership, not asset-name or hierarchy guesses. A rigid
        # inventory can be a root or a descendant of an articulation.
        from pxr import UsdPhysics
        from isaacsim.core.simulation_manager import SimulationManager as SM
        self.articulation_paths.clear()
        simulation=SM.get_physics_simulation_view()
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                native=simulation.create_articulation_view(str(prim.GetPath()))
                if native._backend is None:
                    raise RuntimeError('Cannot classify native articulation: '+str(prim.GetPath()))
                self.articulation_paths.update(path for row in native.link_paths for path in row)
        self.applied.clear();self.principal_axes.clear()
        array=lambda a:np.asarray(a.numpy() if hasattr(a,'numpy') else a,float)
        for name,entry in self.entries.items():
            view=views[entry['view_name']]
            com,axes=view.get_coms();axes=array(axes)[0]
            self.principal_axes[name]=axes/np.linalg.norm(axes)
            self.applied[name]=np.r_[array(view.get_masses()).ravel()[0],
                                     array(com)[0],array(view.get_inertias())[0]]
            self.write_counts[name]={'mass':0,'com':0,'inertia':0}
        self.update()

    def _write_native_properties(self, pending):
        """Commit mass-space properties without a temporary identity frame.

        Tensor set_inertias interprets its matrix in the prim frame and chooses
        new axes. Supplying a diagonal there and then restoring axes is NOT a
        harmless atomic operation for persistent contact state. Author the
        native mass-space moments and selected axes together through MassAPI;
        flush before the next physics step and never write body pose/velocity.
        """
        if not pending: return {}
        from pxr import UsdPhysics, Gf, Sdf
        from omni.physx import get_physx_simulation_interface
        operations=[]
        for name,entry,mass,com,inertia,axes,diagonal,mc,cc,ic in pending:
            api=UsdPhysics.MassAPI(self.stage.GetPrimAtPath(entry['path']))
            if mc: operations.append((api.GetMassAttr(),float(mass)))
            if ic:
                operations.append((api.GetDiagonalInertiaAttr(),Gf.Vec3f(*map(float,diagonal))))
                operations.append((api.GetPrincipalAxesAttr(),
                                   Gf.Quatf(float(axes[0]),Gf.Vec3f(*map(float,axes[1:])))))
            if cc or ic:
                operations.append((api.GetCenterOfMassAttr(),Gf.Vec3f(*map(float,com))))
        if any(not attr for attr,_ in operations):
            raise RuntimeError('Loaded mass attributes must exist before native updates')
        # Resolve all USD handles before entering the change block.
        with Sdf.ChangeBlock():
            for attr,value in operations: attr.Set(value)
        get_physx_simulation_interface().flush_changes()
        native_frames={}
        # PhysX 110.4 ignores live USD mass edits on articulation links. Use its
        # supported full-tensor interface there, never a diagonal tensor in the
        # prim frame. Reject a backend gauge change before another physics step.
        from scipy.spatial.transform import Rotation
        for name,entry,mass,com,inertia,axes,diagonal,mc,cc,ic in pending:
            if entry['path'] not in getattr(self,'articulation_paths',set()): continue
            view=self.views[entry['view_name']]
            if mc: view.set_masses([mass])
            if ic: view.set_inertias(inertia.reshape(1,9))
            native_axes=view.get_coms()[1]
            native_axes=np.asarray(native_axes.numpy() if hasattr(native_axes,'numpy') else native_axes,float)[0]
            native_axes/=np.linalg.norm(native_axes)
            difference=(Rotation.from_quat(np.roll(native_axes,-1))
                        *Rotation.from_quat(np.roll(axes,-1)).inv()).magnitude()
            if difference>np.deg2rad(.001):
                raise RuntimeError('Articulation backend changed principal-axis representation: '+name)
            if cc or ic:
                view.set_coms(positions=[com.tolist()],orientations=[native_axes.tolist()])
            native_frames[name]=native_axes
        return native_frames

    def update(self, *, deferred=()):
        """Apply meaningful load changes, with continuous equivalent axes.

        Static native noise below 0.1 um COM / 1 ppm inertia does not justify
        another mass-frame conversion. All bodies' changes are committed before
        the next physical step. No actor pose or velocity correction is applied.
        """
        from scipy.spatial.transform import Rotation
        if self.views is None: raise RuntimeError('Liquid mass model has no native views')
        pending=[]
        for name,entry in self.entries.items():
            if name in deferred:
                continue
            previous=self.applied[name]
            if entry.get("clamped"):
                # The clamped tube's liquid weight changes as it drains. Keep
                # its initial mass frame out of the live articulation writes.
                liquid_mass = self.states[name].liquid_mass_kg
                if not np.isfinite(liquid_mass) or liquid_mass < 0.:
                    raise ValueError("Invalid liquid mass for clamped reservoir: " + name)
                mass = entry["dry"][0] + liquid_mass
                com=previous[1:4]
                inertia=previous[4:].reshape(3,3)
            else:
                mass,com,inertia=self.properties(name)
            mass_changed=np.float32(mass)!=np.float32(previous[0])
            com_changed=np.linalg.norm(com-previous[1:4])>1e-7
            # Frobenius norm bound, relative to the last actually applied tensor.
            inertia_changed=(np.linalg.norm(inertia-previous[4:].reshape(3,3))
                             > max(1e-12,1e-6*np.linalg.norm(previous[4:])))
            if not (mass_changed or com_changed or inertia_changed):continue
            axes=self.principal_axes[name]
            diagonal=None
            if inertia_changed:
                reference=Rotation.from_quat(np.roll(axes,-1)).as_matrix()
                diagonal,frame=continuous_principal_frame(inertia,reference)
                axes=np.roll(Rotation.from_matrix(frame).as_quat(),1)
                axes/=np.linalg.norm(axes)
            pending.append((name,entry,mass,com,inertia,axes,diagonal,
                            mass_changed,com_changed,inertia_changed))
        native_frames=self._write_native_properties(pending) or {}
        for name,entry,mass,com,inertia,axes,diagonal,mc,cc,ic in pending:
            view=self.views[entry['view_name']]
            applied=self.applied[name].copy()
            if mc:
                applied[0]=mass
                self.write_counts[name]['mass']+=1
            if ic:
                self.write_counts[name]['inertia']+=1
                applied[4:]=inertia.ravel()
            if cc or ic:
                applied[1:4]=com
                self.principal_axes[name]=native_frames.get(name,axes).copy()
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
                       expected_inertia_kg_m2=inertia.tolist(),basis=entry['basis'],
                       native_update_route=('articulation_full_tensor' if entry['path'] in self.articulation_paths
                                            else 'usd_mass_space_batch'))
            if entry.get("clamped"):
                row["native_update_route"] = "clamped_reservoir_mass"
                row["native_mass_frame_basis"] = "initial loaded center of mass and inertia"
            if self.views is not None:
                view = self.views[entry['view_name']]
                array=lambda a:np.asarray(a.numpy() if hasattr(a,'numpy') else a,float)
                row.update(native_mass_kg=float(array(view.get_masses()).ravel()[0]),
                           native_com_local_m=array(view.get_coms()[0])[0].tolist(),
                           native_inertia_kg_m2=array(view.get_inertias())[0].reshape(3,3).tolist())
            out[name]=row
        return out


def prepare_initial_mass(stage,metadata):
    states = {name:SimpleNamespace(volume_ml=float(item.get('initial',{}).get('volume_ml',0.)))
              for name,item in metadata['objects'].items() if 'capacity_ml' in item}
    states['PipetteLiquid'] = SimpleNamespace(volume_ml=0.)
    initialize_inventory_mass(stage,metadata,states)
    model = LiquidMassModel(stage,metadata,states)
    model.author_initial()
    return model

