"""Pose/joint driven conservative simulation chemistry; no strategy or scoring.

All concentrations, flow coefficients and endpoint timing are task simulation
settings. This reduced volume/equivalent model is not CFD or hardware calibration.
"""
from dataclasses import dataclass,asdict
from copy import deepcopy
import math,json,importlib.util
import numpy as np
from pxr import UsdGeom,UsdPhysics,UsdShade,Gf,Sdf,Vt

@dataclass
class MaterialState:
    volume_ml:float=0.
    liquid_mass_kg:float=0.
    acid_mol:float=0.
    base_mol:float=0.
    indicator_ml:float=0.
    endpoint_hold_s:float=0.
    delivered_ml:float=0.

class TitrationProcess:
    def __init__(self,stage,metadata,experiment,body_views=None,liquid_mass_model=None):
        self.stage,self.meta,self.parameters=stage,metadata,deepcopy(experiment)
        self.views=body_views or {};self.time_s=0.;self.spill=MaterialState();self.events=[]
        self.states={name:MaterialState(**{k:v for k,v in item.get('initial',{}).items() if k in MaterialState.__dataclass_fields__}) for name,item in metadata['objects'].items() if 'capacity_ml' in item}
        self.states['PipetteLiquid']=MaterialState()
        self.tip_air_capacity_ml = 0.
        if self.parameters.get("burette_air_purge", False):
            body = stage.GetPrimAtPath(metadata["objects"]["Burette"]["body"])
            self.tip_air_capacity_ml = float(body.GetAttribute("burette:valveDeadVolumeMl").Get())
            if not math.isfinite(self.tip_air_capacity_ml) or self.tip_air_capacity_ml <= 0.:
                raise ValueError("Missing positive calibrated lower outlet volume")
        self.tip_air_remaining_ml = self.tip_air_capacity_ml
        from .liquid_mass import initialize_inventory_mass
        initialize_inventory_mass(stage,metadata,self.states)
        self.initial=deepcopy(self.states)
        self.mass_model=liquid_mass_model
        if self.views:
            if self.mass_model is None:
                raise RuntimeError('Native process requires pre-physics liquid mass initialization')
            self.mass_model.bind(self.views,self.states)
        self._baseline_liquid_mass=sum(v.liquid_mass_kg for v in self.states.values())
        self.indicator_armed=True;self.pipette_pressed=False;self.ejector_armed=True;self.wash_trigger=False
        from .pipette_metering import PipetteStrokeCycle
        self.pipette_meter=PipetteStrokeCycle()
        self.pipette_plunger_m = 0.
        self.aspiration_source = None
        self.plunger_cycle_ml=0.;self.last_positions={};self._baseline_volume=sum(v.volume_ml for v in self.states.values())
        self._baseline_acid=sum(v.acid_mol for v in self.states.values());self._baseline_base=sum(v.base_mol for v in self.states.values())
        from . import pipettor_interface
        self.pipettor_interface = pipettor_interface
        self._create_liquid_visuals()
        from .material_visuals import MaterialVisuals
        self.material_visuals=MaterialVisuals(self)
        from .wash_collision import WashContactMonitor
        self.wash_contacts=WashContactMonitor(stage,metadata) if self.views else None
        self.wash_contact_readback={}
        self._tip_attachment_path = metadata['objects']['Pipettor']['path'] + '/Pipettor/Physics/TipAttachment'
        self._tip_joint_enabled = stage.GetPrimAtPath(self._tip_attachment_path).GetAttribute('physics:jointEnabled')
        self._tip_broken = False
        self._tip_events = None
        self._tip_break_subscription = None
        if self.views and metadata.get('single_round'):
            from omni.physx import get_physx_interface
            from omni.physx.bindings._physx import SimulationEvent

            self._tip_events = get_physx_interface().get_simulation_event_stream_v2()
            self._tip_break_subscription = self._tip_events.create_subscription_to_pop_by_type(
                int(SimulationEvent.JOINT_BREAK), self._on_joint_break)
        self.publish()

    def _on_joint_break(self, event):
        from pxr import PhysicsSchemaTools

        if str(PhysicsSchemaTools.decodeSdfPath(*event.payload['jointPath'])) == self._tip_attachment_path:
            self._tip_broken = True

    def tip_attached(self):
        # Break events are drained after the native step on the Python thread.
        if self._tip_events is not None and not self._tip_broken:
            self._tip_events.pump()
        return not self._tip_broken and bool(self._tip_joint_enabled.Get())

    def close_tip_monitor(self):
        self._tip_break_subscription = None
        self._tip_events = None

    def _native_pose(self,name):
        # A snapshot is valid only inside one synchronous advance call. Keep
        # copies: tensor readback buffers can be reused by the native backend.
        cache=getattr(self,'_step_pose_cache',None)
        if cache is not None and name in cache:return cache[name]
        position,quaternion=self.views[name].get_world_poses()
        array=lambda value:np.asarray(value.numpy() if hasattr(value,'numpy') else value,float)[0].copy()
        pose=(array(position),array(quaternion))
        if cache is not None:cache[name]=pose
        return pose
    def matrix(self,name):
        item=self.meta['objects'][name];p=self.stage.GetPrimAtPath(item['body'])
        if name in self.views:
            p,q=self._native_pose(name)
            from scipy.spatial.transform import Rotation
            m=np.eye(4);m[:3,:3]=Rotation.from_quat(np.roll(q,-1)).as_matrix().T;m[3,:3]=p;return m
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p),float)
    def point(self,name,local):return (np.r_[np.asarray(local,float),1.]@self.matrix(name))[:3]
    def up(self,name):return self.matrix(name)[2,:3]/np.linalg.norm(self.matrix(name)[2,:3])
    def opening(self,name):return self.point(name,self.meta['objects'][name]['opening_local'])
    def _cap_top_geometry(self):
        from scipy.spatial import ConvexHull

        cache = UsdGeom.XformCache()
        geometry = {}
        for name in ("AcidCap", "BaseCap"):
            definition = self.meta["objects"].get(name)
            if definition is None:
                continue
            cap = self.stage.GetPrimAtPath(definition["body"])
            top = self.stage.GetPrimAtPath(definition["body"] + "/Colliders/CapTop")
            if not top or not UsdPhysics.CollisionAPI(top).GetCollisionEnabledAttr().Get():
                continue
            matrix = np.asarray(cache.GetLocalToWorldTransform(top)
                                * cache.GetLocalToWorldTransform(cap).GetInverse())
            vertices = np.asarray(UsdGeom.Mesh(top).GetPointsAttr().Get(), float)
            geometry[name] = ConvexHull(vertices @ matrix[:3, :3] + matrix[3, :3]).equations
        return geometry

    def _first_cap_contact(self, origin, end):
        if not hasattr(self, "_cap_top_planes"):
            self._cap_top_planes = self._cap_top_geometry()
        endpoints = np.asarray([origin, end])
        segment = np.c_[endpoints, np.ones(2)]
        first = None
        for name, planes in self._cap_top_planes.items():
            local = (segment @ np.linalg.inv(self.matrix(name)))[:, :3]
            start, stop = local @ planes[:, :3].T + planes[:, 3]
            outside_start = start > 1e-9
            outside_stop = stop > 1e-9
            if np.any(outside_start & outside_stop):
                continue
            entry = start[outside_start] / (start[outside_start] - stop[outside_start])
            leaving = start[outside_stop] / (start[outside_stop] - stop[outside_stop])
            fraction = float(np.max(entry, initial=0.))
            if fraction <= np.min(leaving, initial=1.) and (first is None or fraction < first):
                first = fraction
        return None if first is None else endpoints[0] + first * (endpoints[1] - endpoints[0])

    def spill_stream_end(self, origin):
        end = np.asarray(origin) + [0., 0., -.08]
        hit = self._first_cap_contact(origin, end)
        return end if hit is None else hit

    def _receiver(self,point,direction=(0,0,-1),exclude=(), *, accept_inside=False):
        point=np.asarray(point,float)
        direction=np.asarray(direction,float);direction/=np.linalg.norm(direction)
        candidates=[]
        for name,item in self.meta['objects'].items():
            if name not in self.states or name in exclude or name in ['Indicator','WashBottle']:continue
            center=self.opening(name);normal=self.up(name)
            denom=float(direction@normal)
            if denom>=-.1:continue
            travel=float((center-point)@normal/denom)
            if accept_inside and travel < 0.:
                # The pipette may discharge below the mouth while its outlet
                # is inside the actual bore. Reject points in or outside the wall.
                local = (np.r_[point, 1.] @ np.linalg.inv(self.matrix(name)))[:3]
                if self._cavity_contains(name, local):
                    candidates.append((0., name))
                continue
            if travel<-.002 or travel>1.0:continue
            crossing=np.asarray(point)+max(0,travel)*direction
            lateral=np.linalg.norm(crossing-center-((crossing-center)@normal)*normal)
            if lateral<item['opening_radius_m']*.90:candidates.append((travel,name))
        if not candidates:
            return None
        travel, receiver = min(candidates)
        if self._first_cap_contact(point, point + max(0., travel) * direction) is not None:
            return None
        return receiver
    def _funnel_receiver(self,point):
        """Receive liquid from a funnel outlet already inside the burette.

        This checks the finite outlet aperture, not the funnel's outer shoulder.
        Physical seating and collision acceptance remain independent checks.
        Other pours and outlets above a mouth retain the downward-ray rule.
        """
        fallback=lambda:self._receiver(point,exclude=('Funnel',))
        if self.up('Funnel')[2]<=.8 or self.up('Burette')[2]<=.8:
            return fallback()
        inverse=np.linalg.inv(self.matrix('Burette'))
        outlet=(np.r_[point,1.]@inverse)[:3]
        axis=self.up('Funnel')@inverse[:3,:3]
        axis/=np.linalg.norm(axis)
        mouth=np.asarray(self.meta['objects']['Burette']['opening_local'],float)
        if not np.isfinite(np.r_[outlet,axis,mouth]).all() or axis[2]<=.8:
            return fallback()
        funnel=self.stage.GetPrimAtPath(self.meta['objects']['Funnel']['body'])
        burette=self.stage.GetPrimAtPath(self.meta['objects']['Burette']['body'])
        radius=float(funnel.GetAttribute('funnel:outletOpeningRadius').Get())
        profile=np.asarray(burette.GetAttribute('burette:levelVolume').Get(),float)
        # Bound the full tilted aperture by a horizontal disk and its vertical
        # extent. Check every bore-profile breakpoint within that interval.
        half_height=radius*math.sqrt(max(0.,1.-axis[2]**2))
        bottom,top=outlet[2]-half_height,outlet[2]+half_height
        if not profile[0,0]<bottom or not top<mouth[2]:
            return fallback()
        heights=np.r_[bottom,profile[(profile[:,0]>bottom)&(profile[:,0]<top),0],top]
        bore=np.interp(heights,profile[:,0],profile[:,2])
        radial=float(np.linalg.norm(outlet[:2]-mouth[:2]))
        if np.all(radial+radius<bore):
            return 'Burette'
        return fallback()
    def transfer(self,source,destination,ml,reason):
        a=self.states[source];ml=min(max(float(ml),0),a.volume_ml)
        if ml<=1e-12:return 0.
        b=self.spill if destination is None else self.states[destination]
        if destination is not None:ml=min(ml,max(0,self.meta['objects'].get(destination,{}).get('capacity_ml',10.)-b.volume_ml))
        if ml<=0:return 0.
        ratio=ml/a.volume_ml
        acid=a.acid_mol*ratio;base=a.base_mol*ratio;indicator=a.indicator_ml*ratio
        liquid_mass=a.liquid_mass_kg*ratio
        a.volume_ml-=ml;a.acid_mol-=acid;a.base_mol-=base;a.indicator_ml-=indicator;a.liquid_mass_kg-=liquid_mass
        b.volume_ml+=ml;b.acid_mol+=acid;b.base_mol+=base;b.indicator_ml+=indicator;b.liquid_mass_kg+=liquid_mass;a.delivered_ml+=ml
        self.events.append({'time_s':self.time_s,'source':source,'destination':destination or 'spill','volume_ml':ml,'liquid_mass_kg':liquid_mass,'reason':reason})
        if len(self.events)>200:self.events=self.events[-200:]
        return ml
    def _body_matrix(self,path):
        # Dynamic instrument readings must come from PhysX, never authored poses.
        paths = self.meta.get('dynamic_body_paths', {})
        name = next((name for name, value in paths.items() if value == path), None)
        if name is None:
            name = next((name for name, item in self.meta['objects'].items()
                         if item.get('body') == path), None)
        if name in self.views:
            from .tool_kinematics import pose_matrix
            return pose_matrix(*self._native_pose(name))
        if self.views:
            raise RuntimeError('Missing native dynamic body view: '+path)
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
            self.stage.GetPrimAtPath(path)), float).T
    def _joint_displacement(self,body_a,body_b,axis=2):
        from .tool_kinematics import relative_axis_displacement
        return relative_axis_displacement(self._body_matrix(body_a), self._body_matrix(body_b), axis)
    def valve_angle_deg(self):
        from .stopcock_geometry import angle_degrees, pose_matrix
        if self.views:
            missing={"Burette", "BurettePlug"}-self.views.keys()
            if missing:raise RuntimeError("Missing native valve body views: "+str(sorted(missing)))
            matrices = []
            for name in ("Burette", "BurettePlug"):
                matrices.append(pose_matrix(*self._native_pose(name)))
            return float(np.clip(angle_degrees(*matrices), 0, 90))
        # Stopped-stage/authoring diagnostics retain the USD-only fallback.
        root = self.meta["objects"]["Burette"]["path"]
        cache = UsdGeom.XformCache()
        matrices = [np.asarray(cache.GetLocalToWorldTransform(
            self.stage.GetPrimAtPath(root+"/Burette/"+part)), float).T
            for part in ("Body", "Plug")]
        return float(np.clip(angle_degrees(*matrices), 0, 90))
    def read_state(self):
        out={name:asdict(value) for name,value in self.states.items()}
        for name,value in self.states.items():
            net=value.base_mol-value.acid_mol;concentration=net/max(value.volume_ml/1000,1e-12)
            if abs(concentration)<1e-7:ph=7.
            elif concentration>0:ph=14+math.log10(max(concentration,1e-14))
            else:ph=-math.log10(max(-concentration,1e-14))
            out[name].update(pH=float(np.clip(ph,0,14)),color='pale_pink' if value.indicator_ml>0 and ph>=8.2 else 'colorless',endpoint=value.endpoint_hold_s>=self.parameters['endpoint_stability_s'])
        if 'Burette' in out:
            out['Burette'].update(self._burette_reading())
            if getattr(self, "tip_air_capacity_ml", 0.):
                out['Burette']['outlet_air_remaining_ml'] = self.tip_air_remaining_ml
        return {'time_s':self.time_s,'containers':out,'spill':asdict(self.spill),'valve_angle_deg':self.valve_angle_deg(),'tip_attached':self.tip_attached(),'conservation':self.conservation(),'mass_properties':self.mass_model.readback() if self.mass_model is not None else {},'events':deepcopy(self.events),'simulation_parameters':deepcopy(self.parameters)}
    def _burette_reading(self):
        from .liquid_surface import burette_inventory_reading
        p=self.stage.GetPrimAtPath(self.meta['objects']['Burette']['body'])
        def attr(name):return float(p.GetAttribute('burette:'+name).Get())
        reading = burette_inventory_reading(self._cavity('Burette'),self.states['Burette'].volume_ml,
            attr('readingZeroZLocal'),attr('readingFiftyZLocal'),attr('readingMlPerM'),
            attr('valveDeadVolumeMl'),upright=float(self.up('Burette')[2])>=1.-1e-6,
            task_inventory_limit_ml=self.meta['objects']['Burette']['capacity_ml'])
        if getattr(self, "tip_air_remaining_ml", 0.) > 1e-8 and self.states["Burette"].volume_ml > 0.:
            reading.update(calibrated_reading_ml=None, calibrated_reading_status="unprimed_outlet")
        return reading

    def _flow_past_outlet_air(self, transfer_ml):
        """Passive flow first displaces the calibrated void below the hinge."""
        remaining = getattr(self, "tip_air_remaining_ml", 0.)
        if remaining <= 1e-10:
            return transfer_ml
        wetted = self.tip_air_capacity_ml - remaining
        available = max(0., self.states["Burette"].volume_ml - wetted)
        displaced = min(transfer_ml, remaining, available)
        self.tip_air_remaining_ml = remaining - displaced
        if self.tip_air_remaining_ml <= 1e-10:
            self.tip_air_remaining_ml = 0.
            return transfer_ml - displaced
        return 0.

    def conservation(self):
        return {'liquid_mass_error_kg':sum(s.liquid_mass_kg for s in self.states.values())+self.spill.liquid_mass_kg-self._baseline_liquid_mass,'volume_error_ml':sum(s.volume_ml for s in self.states.values())+self.spill.volume_ml-self._baseline_volume,'acid_error_mol':sum(s.acid_mol for s in self.states.values())+self.spill.acid_mol-self._baseline_acid,'base_error_mol':sum(s.base_mol for s in self.states.values())+self.spill.base_mol-self._baseline_base}
    def _cavity(self,name):
        from .liquid_surface import CavityProfile
        if not hasattr(self,'liquid_cavities'):self.liquid_cavities={}
        if name not in self.liquid_cavities:
            item=self.meta['objects'][name];prim=self.stage.GetPrimAtPath(item['body'])
            attr=prim.GetAttribute(item.get('prefix','liquid')+':levelVolume')
            if not attr or attr.Get() is None:
                raise ValueError('Missing calibrated liquid cavity: '+name)
            self.liquid_cavities[name]=CavityProfile(attr.Get())
        return self.liquid_cavities[name]
    def _liquid_level(self,name):
        """Upright local height/radius from the asset's complete calibration."""
        return self._cavity(name).upright_level(self.states[name].volume_ml)
    def _profile(self,name):
        return self._cavity(name).table[:,[0,2]].copy()
    def _cavity_contains(self, name, point):
        table = self._cavity(name).table
        if not table[0, 0] < point[2] < table[-1, 0]:
            return False
        radius = float(np.interp(point[2], table[:, 0], table[:, 2]))
        return bool(np.linalg.norm(point[:2]) < radius)

    def _liquid_contains(self,name,local):
        point = np.asarray(local, float)[:3]
        return self._cavity_contains(name, point) and self.surface_clearance(name, point) < 0.

    def surface_clearance(self, name, local_point):
        """Signed distance above the gravitational liquid surface, in body coordinates."""
        normal = self.matrix(name)[:3, 2].copy()
        normal /= np.linalg.norm(normal)
        level = self._cavity(name).surface_height(self.states[name].volume_ml, normal)
        return float(np.asarray(local_point)[:3] @ normal - level)

    def _create_liquid_visuals(self):
        self.liquid_profiles={};self.liquid_cache={};self.visual_elapsed=0.
        self.visual_mix_time = 0.
        self.visual_pink = {}
        for name,item in self.meta['objects'].items():
            if name not in self.states or name in ['Indicator','WashBottle']:continue
            path=item['body']+'/TaskLiquid';mesh=UsdGeom.Mesh.Define(self.stage,path)
            mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True);mesh.CreatePurposeAttr('render')
            # The stage-level glass settings select the flask liquids after creation.
            UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar('enableFastRefractionShadow',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
            # Clear only this owned visualization's former Cylinder transform.
            UsdGeom.Xformable(mesh).ClearXformOpOrder()
            from .liquid_material import create
            if name == "Flask1":
                # Surface tint avoids amplifying color along grazing rays
                # through the shallow liquid. Mild roughness softens grazing ray artifacts.
                water = create(self.stage, path+'Material', absorption_depth=0., roughness=.10)
            elif name == "Waste":
                water = create(self.stage, path+'Material', roughness=.14)
            else:
                water = create(self.stage, path+'Material')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(water)
            profile=self._cavity(name).visual_profile(1.);segments=32;points=[]
            for z,r in profile:
                points.extend([[r*math.cos(2*math.pi*j/segments),r*math.sin(2*math.pi*j/segments),z] for j in range(segments)])
            faces=[]
            for ring in range(len(profile)-1):
                for j in range(segments):
                    k=(j+1)%segments;a=ring*segments+j;b=ring*segments+k;c=(ring+1)*segments+k;d=(ring+1)*segments+j
                    faces.extend([[a,b,c],[a,c,d]])
            faces.append(list(range(segments-1,-1,-1)));faces.append(list(range((len(profile)-1)*segments,len(profile)*segments)))
            self.liquid_profiles[name]=(np.asarray(points),faces,profile)
        # Task-owned gravity streams represent only actual material transfers.
        for name in self.states:
            if name=='PipetteLiquid':continue
            curve=UsdGeom.BasisCurves.Define(self.stage,'/World/Experiment/Flows/'+name);curve.CreateTypeAttr('linear');curve.CreateCurveVertexCountsAttr([2]);curve.CreatePointsAttr([Gf.Vec3f(0),Gf.Vec3f(0)]);curve.CreateWidthsAttr([.0012]);curve.SetWidthsInterpolation(UsdGeom.Tokens.constant);curve.CreateDisplayColorAttr([Gf.Vec3f(.65,.84,.96)]);curve.CreateVisibilityAttr('invisible')
    @staticmethod
    def _clip_volume(points,faces,normal,height):
        clipped=[];edges=[]
        for face in faces:
            polygon=[points[i] for i in face];out=[]
            for a,b in zip(polygon,polygon[1:]+polygon[:1]):
                da=float(a@normal-height);db=float(b@normal-height)
                if da<=1e-10:out.append(a)
                if (da<0)!=(db<0):
                    crossing=a+(b-a)*da/(da-db);out.append(crossing);edges.append(crossing)
            if len(out)>=3:clipped.append(out)
        if len(edges)>=3:
            edge_points=np.asarray(edges)
            _,kept=np.unique(np.round(edge_points,9),axis=0,return_index=True)
            unique=edge_points[np.sort(kept)];center=unique.mean(axis=0)
            axis=np.array([1.,0,0]) if abs(normal[0])<.9 else np.array([0.,1,0]);u=np.cross(axis,normal);u/=np.linalg.norm(u);v=np.cross(normal,u)
            angle=np.arctan2((unique-center)@v,(unique-center)@u);clipped.append(list(unique[np.argsort(angle)]))
        volume=0.
        for polygon in clipped:
            for i in range(1,len(polygon)-1):volume+=float(polygon[0]@np.cross(polygon[i],polygon[i+1]))/6
        return abs(volume),clipped
    def _liquid_mesh(self,name):
        points,faces,profile=self.liquid_profiles[name];normal=self.matrix(name)[:3,2].copy();normal/=np.linalg.norm(normal)
        state = self.states[name]
        target = state.volume_ml
        air = getattr(self, "tip_air_remaining_ml", 0.) if name == "Burette" else 0.
        waves = self.material_visuals.flask_waves if name == "Flask1" else ()
        indicator = state.indicator_ml if name == "Flask1" else 0.
        signature = np.r_[target, indicator, air, normal, self.time_s if waves else -1.]
        if name in self.liquid_cache:
            cached=self.liquid_cache[name]
            if np.allclose(cached, signature, atol=1e-10, rtol=0):return
        self.liquid_cache[name]=signature
        # Quantitative plane comes from the unscaled calibrated cavity. The
        # inset render mesh is deliberately smaller and is not a volume meter.
        capacity = self._cavity(name)
        level=capacity.surface_height(target + air, normal)
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(self.meta['objects'][name]['body'] + '/TaskLiquid'))
        from .liquid_surface import indicator_puddle_mesh, inset_render_points, upright_liquid_mesh
        surface = None
        if name == "Waste" and normal[2] > 0. and np.linalg.norm(normal[:2]) <= 1e-4 and level - profile[0, 0] >= .00005:
            surface = upright_liquid_mesh(profile, level)
        elif (
            name == "Flask1" and not waves and normal[2] >= .9999
            and 0. < target <= self.initial[name].indicator_ml + 1e-9
            and abs(target - indicator) <= 1e-9
        ):
            surface = indicator_puddle_mesh(target, profile[0, 0])
        if surface is not None:
            vertices, counts, indices, normals = surface
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts.astype(np.int32)))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.astype(np.int32)))
            mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            return
        if name == "Waste":
            mesh.GetNormalsAttr().Clear()
        points,visual_radius_scale=inset_render_points(profile,normal,level)
        volume,polygons=self._clip_volume(points,faces,normal,level)
        if waves and polygons and np.allclose(np.asarray(polygons[-1]) @ normal, level, atol=1e-8, rtol=0):
            from .liquid_surface import impact_ripple
            depth = max(0., float(level - np.min(points @ normal)))
            polygons.extend(impact_ripple(polygons.pop(), normal, self.matrix(name), waves, depth))
        if air > 1e-8 and polygons:
            lower_plane = capacity.surface_height(air, normal)
            edge_vertices = np.concatenate(polygons)
            indices = np.r_[0, np.cumsum([len(polygon) for polygon in polygons])]
            section_faces = [list(range(a, b)) for a, b in zip(indices, indices[1:])]
            _, polygons = self._clip_volume(edge_vertices, section_faces, -normal, -lower_plane)
        vertices=[];counts=[];indices=[]
        for polygon in polygons:
            start=len(vertices);vertices.extend(polygon);counts.append(len(polygon));indices.extend(range(start,start+len(polygon)))
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in vertices]);mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices)
        if name == "Flask1":
            # Fabric needs a new normal buffer when the indicator puddle changes topology.
            normals = Vt.Vec3fArray()
            if counts:
                points = np.asarray(vertices)
                stops = np.cumsum(counts)
                starts = np.r_[0, stops[:-1]]
                following = np.arange(1, len(points) + 1)
                following[stops - 1] = starts
                face_normals = np.add.reduceat(np.cross(points, points[following]), starts)
                face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-20)
                normals = Vt.Vec3fArray.FromNumpy(np.repeat(face_normals, counts, axis=0).astype(np.float32))
            mesh.CreateNormalsAttr().Set(normals)
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    def publish(self):
        elapsed = max(0., self.time_s - self.visual_mix_time)
        self.visual_mix_time = self.time_s
        for name in self.states:
            curve=UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/World/Experiment/Flows/'+name))
            if curve:curve.CreateVisibilityAttr('invisible')
        for event in self.events:
            if (self.time_s-event.get('time_s',0)>.06 or 'source' not in event
                    or event['destination']=='PipetteLiquid'):continue
            name=event['source'];curve=UsdGeom.BasisCurves(self.stage.GetPrimAtPath('/World/Experiment/Flows/'+name))
            if not curve:continue
            if name=='PipetteLiquid':start=self.material_visuals.start(name)
            elif name in ['Burette','Funnel','Indicator']:start=self.point(name,[0,0,0])
            elif name=='WashBottle':start=self.point(name,[0,.07,.1255])
            else:start=self.opening(name)
            destination = event['destination']
            end = (self.opening(destination) if destination in self.meta['objects']
                   else self.spill_stream_end(start))
            curve.CreatePointsAttr([Gf.Vec3f(*map(float,start)),Gf.Vec3f(*map(float,end))]);curve.CreateVisibilityAttr('inherited')
        self.material_visuals.update()
        for name,item in self.meta['objects'].items():
            if name not in self.states:continue
            state=self.states[name];p=self.stage.GetPrimAtPath(item['body'])
            for key,value in asdict(state).items():p.CreateAttribute('titration:'+key,Sdf.ValueTypeNames.Double).Set(value)
            liquid=UsdGeom.Mesh(self.stage.GetPrimAtPath(item['body']+'/TaskLiquid'))
            if liquid:
                liquid.CreateVisibilityAttr('inherited' if state.volume_ml>1e-5 else 'invisible')
                if state.volume_ml>1e-5:self._liquid_mesh(name)
                from .liquid_material import PALE_PINK, SAMPLE_SURFACE_PINK, update
                net = (state.base_mol - state.acid_mol) / max(state.volume_ml / 1000., 1e-12)
                # Approximate a continuous indicator equilibrium and finite mixing.
                # Endpoint scoring uses the measured concentrations independently.
                target = 0.
                if net > 0 and state.indicator_ml > 0:
                    ph = 14. + math.log10(net)
                    target = 1. / (1. + 10. ** (9.4 - ph))
                previous = self.visual_pink.get(name, target)
                mixed = target + (previous - target) * math.exp(-elapsed / .65)
                if abs(mixed - target) < 1e-5:
                    mixed = target
                self.visual_pink[name] = mixed
                if mixed != previous or elapsed == 0.:
                    pink_color = SAMPLE_SURFACE_PINK if name == "Flask1" else PALE_PINK
                    update(self.stage, item['body']+'/TaskLiquidMaterial', mixed, pink_color=pink_color)
    def advance(self,dt):
        self._step_pose_cache={}
        try:
            dt=float(dt);self.time_s+=dt
            # Gravity-fed burette: actual valve angle, gravity orientation, head and receiver.
            angle=self.valve_angle_deg();s=self.states['Burette'];vertical=max(0,float(self.up('Burette')[2]))
            if angle>1 and vertical>.7 and s.volume_ml>0:
                point=self.point('Burette',[0,0,0]);receiver=self._receiver(point,exclude=('Burette',))
                flow=.8*math.sin(math.radians(angle))**2*math.sqrt(max(s.volume_ml,0)/50)*vertical
                self.transfer('Burette',receiver,self._flow_past_outlet_air(flow*dt),'actual_valve_gravity')
                if s.volume_ml <= 1e-8 and getattr(self, "tip_air_capacity_ml", 0.):
                    self.tip_air_remaining_ml = self.tip_air_capacity_ml
            # Pouring is derived from true vessel tilt and open-mouth world coordinates.
            for name in ['AcidBottle','BaseBottle','Flask1','Flask2','Flask3','Beaker1','Beaker2','Funnel']:
                if self.states[name].volume_ml<=0:continue
                tilt=math.degrees(math.acos(np.clip(self.up(name)[2],-1,1)))
                if tilt>65:
                    point=self.opening(name);receiver=self._receiver(point,exclude=(name,))
                    self.transfer(name,receiver,min(18.,(tilt-65)*.4)*dt,'actual_open_vessel_tilt')
            # Funnel drains only through the true downward outlet into the burette mouth.
            if self.states['Funnel'].volume_ml>0 and self.up('Funnel')[2]>.8:
                point=self.point('Funnel',[0,0,0]);receiver=self._funnel_receiver(point)
                self.transfer('Funnel',receiver,8*dt,'gravity_funnel_outlet')
            pip=self.meta['objects']['Pipettor']['path']+'/Pipettor';cache=UsdGeom.XformCache()
            press=self._joint_displacement(pip+'/Body',pip+'/Plunger');eject=self._joint_displacement(pip+'/Body',pip+'/Ejector')
            attached=self.tip_attached()
            setting=float(self.stage.GetPrimAtPath(pip).GetAttribute('pipettor:settingMl').Get())
            outlet=self._body_matrix(pip+'/Tip')[:3,3]
            source=None
            if self.pipette_meter.aspiration_armed:
                for name in ['AcidBottle','BaseBottle','Beaker1','Beaker2']:
                    local=np.r_[outlet,1]@np.linalg.inv(self.matrix(name))
                    if self._liquid_contains(name,local):
                        source=name;break
            self.pipette_plunger_m = press
            self.aspiration_source = source if attached else None
            actions=self.pipette_meter.observe(press,self.states['PipetteLiquid'].volume_ml,
                                              setting,attached,source is not None)
            for direction,ml,reason in actions:
                if direction=='aspirate':
                    self.transfer(source,'PipetteLiquid',ml,reason)
                else:
                    receiver=self._receiver(outlet, accept_inside=True)
                    self.transfer('PipetteLiquid',receiver,ml,reason)
            self.pipette_pressed=self.pipette_meter.first_latched
            if eject<-.0074 and attached:
                self.pipettor_interface.release_tip(self.stage,pip,tip_view=self.views['PipettorTip']._physics_rigid_body_view)
                # release_tip flushes native changes; subsequent reads must be fresh.
                self._step_pose_cache.clear()
                self.events.append({'time_s':self.time_s,'event':'actual_ejector_tip_release'})
            ind=self.meta['objects']['Indicator']['path'];displacement=self._joint_displacement(ind+'/Body',ind+'/Button')
            if displacement<-.0058 and self.indicator_armed:
                receiver=self._receiver(self.point('Indicator',[0,0,0]),exclude=('Indicator',))
                self.transfer('Indicator',receiver,self.parameters['indicator_drop_ml'],'actual_indicator_button');self.indicator_armed=False
            if displacement>-.0004:self.indicator_armed=True
            # Explicit rigid-wall squeeze approximation: real bilateral normal
            # forces at least 3 N per finger, not commanded closure/proximity. The
            # threshold and 3 mL/s rate are simulation settings, not calibration.
            self.wash_contact_readback=(self.wash_contacts.consume(dt)
                                        if self.wash_contacts is not None else {})
            if any(reading['squeezing'] for reading in self.wash_contact_readback.values()):
                point=self.point('WashBottle',[0,.07,.1255])
                direction=np.asarray([0,.84000957,.54257154])@self.matrix('WashBottle')[:3,:3]
                receiver=self._receiver(point,direction,exclude=('WashBottle',))
                self.transfer('WashBottle',receiver,3*dt,'actual_bilateral_contact_squeeze')
            for name,state in self.states.items():
                net=(state.base_mol-state.acid_mol)/max(state.volume_ml/1000,1e-12)
                pink=state.indicator_ml>0 and net>10**(-5.8)
                state.endpoint_hold_s=state.endpoint_hold_s+dt if pink else 0.
            errors=self.conservation();assert abs(errors['volume_error_ml'])<1e-7 and abs(errors['acid_error_mol'])<1e-10 and abs(errors['base_error_mol'])<1e-10 and abs(errors['liquid_mass_error_kg'])<1e-10,errors
            if self.mass_model is not None:
                # Bundle sub-milligram changes before waking the tabletop flask.
                # Geometry, flow, inventory and contact checks still run every step.
                defer_flask = (self.meta.get("batch_tabletop_flask_load") and angle > 1.
                               and round(self.time_s / dt) % 8 != 0)
                self.mass_model.update(deferred=("Flask1",) if defer_flask else ())
                # Native mass/COM writes precede visualization; do not retain poses
                # across that mutation boundary even though no physics step occurs.
                self._step_pose_cache.clear()
            self.visual_elapsed+=dt
            if self.visual_elapsed>=1/24:
                self.publish();self.visual_elapsed=0.
        finally:
            # Public geometry reads and the next physical step are never cached.
            self._step_pose_cache=None
    def reset(self):
        self.tip_air_remaining_ml = getattr(self, "tip_air_capacity_ml", 0.)
        # Pose/joint reset is performed by runtime.load_scene, material state reset here.
        self.states=deepcopy(self.initial);self.spill=MaterialState();self.time_s=0.;self.events=[];self.indicator_armed=True;self.pipette_pressed=False;self.pipette_meter.reset()
        self.pipette_plunger_m = 0.
        self.aspiration_source = None
        self.visual_pink.clear()
        if self.mass_model is not None:
            self.mass_model.states=self.states;self.mass_model.update()
        self.publish()
