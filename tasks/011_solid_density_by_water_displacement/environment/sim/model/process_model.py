"""Pose/contact-driven density process. No robot strategy, stage flags or scores."""
import math
from collections import deque
import numpy as np
from pxr import UsdGeom,UsdShade,Sdf,Gf,Vt,Usd
from . import scene,scale_interface,cable_visual
from .liquid_geometry import Cavity,rotation,immersed_mesh_volume,immersed_mesh_properties,clipped_triangles

def _pose_motion_window(history,time_s,world_point,quaternion_wxyz,window_s=.1):
    """Near-field motion indicator from actual poses, not solver velocities.

    Pairwise excursion within the short window retains out-and-back motion even
    when the first and last poses coincide. Rates use the observed time span.
    """
    p=np.asarray(world_point,float);q=np.asarray(quaternion_wxyz,float)
    q=q/np.linalg.norm(q);history.append((float(time_s),p.copy(),q.copy()))
    while len(history)>1 and history[1][0]<=time_s-window_s:history.popleft()
    times=np.array([x[0] for x in history]);points=np.array([x[1] for x in history]);quats=np.array([x[2] for x in history])
    span=float(times[-1]-times[0])
    excursion=float(np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2).max())
    angles=2*np.arccos(np.clip(np.abs(quats@quats.T),0.,1.))
    angle_excursion=float(angles.max());endpoint=float(np.linalg.norm(points[-1]-points[0]));endpoint_angle=float(angles[0,-1])
    return {"method":"world_point_body_pose_window","window_s":float(window_s),"observed_span_s":span,
            "world_point_m":p.tolist(),"translation_excursion_m":excursion,"angular_excursion_rad":angle_excursion,
            "endpoint_translation_rate_mps":endpoint/span if span>0 else 0.,
            "endpoint_angular_rate_radps":endpoint_angle/span if span>0 else 0.,
            "translation_rate_mps":max(endpoint,excursion)/span if span>0 else 0.,
            "angular_rate_radps":max(endpoint_angle,angle_excursion)/span if span>0 else 0.}


def _actor_pose_velocity(previous,time_s,position,quaternion_wxyz):
    """World-frame actor-root finite difference; leaves native state untouched."""
    p=np.asarray(position,float);q=np.asarray(quaternion_wxyz,float)
    dt=float(time_s-previous[0]) if previous is not None else 0.
    linear=np.zeros(3);angular=np.zeros(3)
    if dt>0:
        linear=(p-previous[1])/dt
        angular=(rotation(q)*rotation(previous[2]).inv()).as_rotvec()/dt
    return {"source":"world_actor_pose_difference","observed_dt_s":dt,
            "root_world_position_m":p.tolist(),"root_linear_velocity_mps":linear.tolist(),
            "angular_velocity_radps":angular.tolist()}

def _rigid_point_velocity(motion,world_point):
    return np.asarray(motion['root_linear_velocity_mps'])+np.cross(
        motion['angular_velocity_radps'],np.asarray(world_point)-motion['root_world_position_m'])

def create_visuals(stage,meta):
    path=scene.BASE+'/Looks/Water';m=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+'/Shader');s.CreateImplementationSourceAttr('sourceAsset');s.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl');s.SetSourceAssetSubIdentifier('OmniGlass','mdl')
    s.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(1.333);s.CreateInput('frosting_roughness',Sdf.ValueTypeNames.Float).Set(.025);s.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.99,.995,1));s.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False);s.CreateOutput('out',Sdf.ValueTypeNames.Token);m.CreateSurfaceOutput('mdl').ConnectToSource(s.ConnectableAPI(),'out')
    for name in scene.CONTAINERS:
        mesh=UsdGeom.Mesh.Define(stage,scene.BASE+'/Water/'+name);mesh.CreateSubdivisionSchemeAttr('none');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(m)
    curves=UsdGeom.BasisCurves.Define(stage,scene.BASE+'/Water/Stream');curves.CreateTypeAttr('linear');curves.CreateWidthsAttr([.001]);curves.SetWidthsInterpolation('constant');UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(m)

class ProcessModel:
    def __init__(self,r):
        self.r=r;self.cavities={n:Cavity(r.meta['objects'][n]) for n in scene.CONTAINERS};self.volumes={n:float(r.meta['objects'][n]['initial_water_ml']) for n in scene.CONTAINERS};self.initial_total=sum(self.volumes.values());self.spill=0.;self.parcels=[];self.levels={};self.motion={n:0. for n in self.volumes};self.quiet={n:0. for n in self.volumes};self.transferred={n:0. for n in self.volumes};self.flow={n:0. for n in self.volumes};self.mass_cache={};self.immersed=0.;self.immersed_metal=0.;self.wet_line=0.;self.buoyancy_point=np.zeros(3);self.buoyancy=0.;self.tare_count=0;self.tare_offset=0.;self.filtered=0.;self.display=0.;self.raw=0.;self.load=0.;self.history=[];self.load_change_time=-3.;self.button_pressed=False;self.tare_last_time=None;self.last_immersion=0.
        self.transferred_between = {}
        self.spilled_from = dict.fromkeys(self.volumes, 0.)
        self.meshes=[(np.asarray(m['points_m']),np.asarray(m['triangles'],int)) for m in r.meta['sample']['metal_meshes']]
        self.metal_volume=sum(abs(float(np.einsum('ij,ij->i',v[f[:,0]],np.cross(v[f[:,1]],v[f[:,2]])).sum())/6)*1e6 for v,f in self.meshes)
        self._sample_pose_history=deque();self._actor_pose_previous={};self._container_pose_history={n:deque() for n in scene.CONTAINERS};self.body_pose_motion={};state=r.object_states();self._update_body_pose_motion(state)
        self.compute_surfaces(state);self.sync_visuals()
    def _update_body_pose_motion(self,state):
        time_s=self.r.steps*scene.DT
        for name in ('sample',*scene.CONTAINERS):
            body=state[name];p=np.asarray(body['position_m'],float);q=np.asarray(body['quaternion_wxyz'],float)
            actual=_actor_pose_velocity(self._actor_pose_previous.get(name),time_s,p,q)
            actual.update({"raw_native_linear_velocity_mps":list(body['linear_velocity_mps']),
                           "raw_native_angular_velocity_radps":list(body['angular_velocity_radps'])})
            if name in self.cavities:
                actual['quiet_window']=_pose_motion_window(self._container_pose_history[name],time_s,p,q)
            self.body_pose_motion[name]=actual;self._actor_pose_previous[name]=(time_s,p.copy(),q.copy())
        self._update_sample_water_motion(state)
    def _update_sample_water_motion(self,state):
        sample=state['sample'];local_com=self.r.body_views['sample'].get_coms()[0]
        local_com=np.asarray(local_com.numpy() if hasattr(local_com,"numpy") else local_com,float).reshape(-1,3)[0]
        world_com=np.asarray(sample['position_m'])+rotation(sample['quaternion_wxyz']).apply(local_com)
        self.sample_water_motion=_pose_motion_window(self._sample_pose_history,self.r.steps*scene.DT,world_com,sample['quaternion_wxyz'])
        self.sample_water_motion.update({
            "method":"world_COM_body_pose_window","world_com_position_m":world_com.tolist(),
            "raw_native_linear_velocity_mps":list(sample['linear_velocity_mps']),
            "raw_native_angular_velocity_radps":list(sample['angular_velocity_radps']),
            "scope":"Pose-based near-field quiescence indicator; native body velocity telemetry remains unmodified"})
    def _inside(self,state,name):
        body=state['sample'];v=rotation(state[name]['quaternion_wxyz']).inv().apply(np.asarray(body['position_m'])-state[name]['position_m']);return np.linalg.norm(v[:2])<self.cavities[name].info['opening_radius_m']-self.r.meta['sample']['body_radius_m']+.0005 and -.06<v[2]<self.cavities[name].rim+.06
    def _wet_line(self,state,name,h):
        root=self.r.meta['sample'];a=np.asarray(state['sample']['position_m'])+rotation(state['sample']['quaternion_wxyz']).apply(root['line_anchor_local_m']);b=np.asarray(state['ring']['position_m'])+rotation(state['ring']['quaternion_wxyz']).apply(root.get('ring_anchor_local_m',[-.0111125,0,0]));points=cable_visual.centerline(a,b,None);middle=(points[:-1]+points[1:])/2;length=np.linalg.norm(np.diff(points,axis=0),axis=1);level=self.levels.get(name);p=np.asarray(state[name]['position_m']);R=rotation(state[name]['quaternion_wxyz']).as_matrix();local=(middle-p)@R;c=self.cavities[name];inside=(np.linalg.norm(local[:,:2],axis=1)<c.info['opening_radius_m'])&(local[:,2]>=c.floor)&(local[:,2]<=c.rim)&(middle[:,2]<h);weights=length*inside;total=float(weights.sum());volume=total*math.pi*root['line_radius_m']**2*1e6;centroid=(weights[:,None]*middle).sum(0)/max(total,1e-15) if total else a
        return volume,centroid
    def compute_surfaces(self,state):
        bp=np.asarray(state['sample']['position_m']);br=rotation(state['sample']['quaternion_wxyz']).as_matrix();self.immersed=0.;self.immersed_metal=0.;self.wet_line=0.;self.sample_container=None
        for name,c in self.cavities.items():
            p=np.asarray(state[name]['position_m']);R=rotation(state[name]['quaternion_wxyz']).as_matrix();h=c.plane(self.volumes[name],p,R);immersed=0.;metal=0.;line=0.;metal_center=bp;line_center=bp
            if self.volumes[name]>0 and self._inside(state,name):
                for _ in range(12):
                    metal,metal_center=immersed_mesh_properties(self.meshes,bp,br,h);line,line_center=self._wet_line(state,name,h);immersed=metal+line;new=c.plane(self.volumes[name]+immersed,p,R)
                    if abs(new-h)<.000001:h=new;break
                    h=new
                metal,metal_center=immersed_mesh_properties(self.meshes,bp,br,h);line,line_center=self._wet_line(state,name,h);immersed=metal+line;self.immersed=immersed;self.immersed_metal=metal;self.wet_line=line;self.buoyancy_point=metal_center;self.sample_container=name
            self.levels[name]={'h':float(h),'position':p,'R':R,'immersed_ml':float(immersed),'metal_ml':metal,'metal_center_world_m':metal_center,'line_ml':line,'line_center_world_m':line_center,'lip':c.lip_world(p,R)}
    def _flow_and_flight(self,dt,state):
        self.flow={n:0. for n in self.volumes};born=[]
        for name,c in self.cavities.items():
            level=self.levels[name];head=max(0.,level['h']-level['lip'][2]);excess=max(0.,self.volumes[name]+level['immersed_ml']-c.volume_below(level['lip'][2],level['position'],level['R']))
            if head<.00002 or excess<1e-5 or self.volumes[name]<=0:continue
            width=.006 if name=='cylinder' else .008;rate=(2/3)*.62*width*math.sqrt(2*9.81)*head**1.5*1e6;amount=min(self.volumes[name],excess,rate*dt)
            if amount<=0:continue
            local_outlet=level['R'].T@(level['lip']-level['position']);direction=level['R']@np.r_[local_outlet[:2]/max(np.linalg.norm(local_outlet[:2]),1e-12),0.];source=level['lip']+direction*.0008;velocity=_rigid_point_velocity(self.body_pose_motion[name],source)+direction*math.sqrt(2*9.81*head)
            self.volumes[name]-=amount;self.flow[name]=amount/dt;born.append({'p':source,'v':velocity,'ml':amount,'source':name,'old':source.copy()})
        surviving=[]
        for packet in self.parcels+born:
            old=packet['p'].copy();new=old+packet['v']*dt+np.array([0,0,-.5*9.81*dt*dt]);packet['v']+=np.array([0,0,-9.81*dt]);captured=False
            for name,c in self.cavities.items():
                if name==packet['source']:continue
                level=self.levels[name];R=level['R'];p=level['position'];a=R.T@(old-p);b=R.T@(new-p);rim=c.rim
                if a[2]>=rim and b[2]<=rim and a[2]>b[2]:
                    hit=a+(b-a)*(a[2]-rim)/(a[2]-b[2])
                    if np.linalg.norm(hit[:2])<=c.mouth_radius-.0005:
                        amount = packet['ml']
                        self.volumes[name] += amount
                        self.transferred[name] += amount
                        pair = (packet['source'], name)
                        self.transferred_between[pair] = self.transferred_between.get(pair, 0.) + amount
                        self.motion[name] = max(self.motion[name], min(.08, np.linalg.norm(packet['v'])*.02))
                        captured = True
                        break
            if captured:continue
            if new[2] < self.r.meta["task_frame_translation_m"][2] - .002:
                self.spill += packet['ml']
                self.spilled_from[packet['source']] += packet['ml']
                continue
            packet['old']=old;packet['p']=new;surviving.append(packet)
        self.parcels=surviving
    def _scale(self,dt,state):
        force=0.;contact=False;root=self.r.meta['balance']['root'];button=root+'/TareButton'
        for row in list(self.r.contact_pairs.values()):
            if ('Thin_Rolled_WeighingPan_Collider' in row['collider0'] or 'Thin_Rolled_WeighingPan_Collider' in row['collider1']):force+=abs(row['impulse_Ns'][2])/dt
            if any(x.startswith(button) for x in (row['actor0'],row['actor1'])) and any(x.startswith('/World/DualArm/') for x in (row['actor0'],row['actor1'])) and np.linalg.norm(row['impulse_Ns'])>1e-8:contact=True
        self.raw=force/9.81*1000
        displacement=scale_interface.button_displacement_from_physics_poses(state['balance']['position_m'],state['balance']['quaternion_wxyz'],state['tare_button']['position_m']);pressed=displacement>=self.r.meta['balance']['tare_trigger_displacement_m'] and contact
        if pressed and not self.button_pressed:self.tare_count+=1;self.tare_offset=self.raw;self.filtered=0.;self.tare_last_time=self.r.steps*dt
        self.button_pressed=pressed;self.button_displacement=displacement
        if abs(self.raw-self.load)>1.0:self.load_change_time=self.r.steps*dt
        self.load=self.raw;self.filtered+=(self.raw-self.tare_offset-self.filtered)*(1-math.exp(-dt/.22));self.display=round(np.clip(self.filtered,-500,500),2);self.history.append(self.filtered)
        if len(self.history)>int(.3/dt):self.history.pop(0)
        self.scale_stable=self.r.steps*dt-self.load_change_time>=3. and len(self.history)>20 and np.ptp(self.history)<.03
    def update(self,dt):
        state=self.r.object_states();self._update_body_pose_motion(state);self.compute_surfaces(state);self._flow_and_flight(dt,state);self.compute_surfaces(state);self._scale(dt,state);rho=self.r.meta['experiment']['water_density_kg_m3'];self.buoyancy=rho*self.immersed_metal*1e-6*9.81
        if self.immersed>0:
            velocity=_rigid_point_velocity(self.body_pose_motion['sample'],self.buoyancy_point);drag=-.5*rho*.8*math.pi*.01**2*np.linalg.norm(velocity)*velocity;force=drag+np.array([0,0,self.buoyancy]);self.r.body_views['sample'].apply_forces_and_torques_at_pos(forces=force[None,:],positions=self.buoyancy_point[None,:],local_frame=False)
            if self.sample_container:self.r.body_views[self.sample_container].apply_forces_and_torques_at_pos(forces=(-force)[None,:],positions=self.buoyancy_point[None,:],local_frame=False)
        for name,c in self.cavities.items():
            window=self.body_pose_motion[name]['quiet_window'];speed=window['translation_rate_mps']+c.mouth_radius*window['angular_rate_radps'];self.motion[name]=max(self.motion[name]*math.exp(-dt/.30),min(.2,speed*.5),min(.15,self.flow[name]*.001))
            if name==self.sample_container:
                sample_speed=self.sample_water_motion['translation_rate_mps']+.5*self.r.meta['sample']['body_height_m']*self.sample_water_motion['angular_rate_radps']
                self.motion[name]=max(self.motion[name],min(.15,.5*sample_speed),min(.1,abs(self.immersed-self.last_immersion)*.02/dt))
            self.quiet[name]=self.quiet[name]+dt if self.motion[name]<.001 else 0.
            level=self.levels[name];center=c.centroid(level['h'],level['position'],level['R']);volume=self.volumes[name]
            if volume>1e-8 and level['immersed_ml']>0:
                metal_local=level['R'].T@(level['metal_center_world_m']-level['position']);line_local=level['R'].T@(level['line_center_world_m']-level['position']);center=((volume+level['immersed_ml'])*center-level['metal_ml']*metal_local-level['line_ml']*line_local)/volume
            self.r.update_water_mass(name,volume,center)
        self.last_immersion=self.immersed
        if abs(sum(self.volumes.values())+sum(p['ml'] for p in self.parcels)+self.spill-self.initial_total)>1e-7:raise RuntimeError('Water conservation failed')
    def state(self):
        water={}
        for name,c in self.cavities.items():
            v=self.levels[name];upright=float(v['R'][2,2]);local_z=float((v['h']-v['position'][2])/upright) if abs(upright)>.01 else None;reading=float(np.interp(local_z,np.array(c.info['level_volume_table'])[:,0],np.array(c.info['level_volume_table'])[:,1])) if local_z is not None and upright>.99 else None
            water[name]={'volume_ml':self.volumes[name],'free_surface_world_z_m':v['h'],'surface_center_local_z_m':local_z,'graduated_reading_ml':reading,'flow_mlps':self.flow[name],'motion_mps':self.motion[name],'quiet_time_s':self.quiet[name],'received_ml':self.transferred[name],'immersed_solid_ml':v['immersed_ml'],'outlet_world_m':v['lip'].tolist(),'outlet_velocity_mps':_rigid_point_velocity(self.body_pose_motion[name],v['lip']).tolist(),'outlet_velocity_source':'world_actor_pose_difference_at_outlet','outlet_local_m':(v['R'].T@(v['lip']-v['position'])).tolist()}
        return {'water':water,'sample_water_motion':dict(self.sample_water_motion),'body_pose_motion':self.body_pose_motion,'water_spill_ml':self.spill,'water_in_flight_ml':sum(p['ml'] for p in self.parcels),'water_conservation_total_ml':sum(self.volumes.values())+sum(p['ml'] for p in self.parcels)+self.spill,'sample_immersed_volume_ml':self.immersed_metal,'immersed_free_line_volume_ml':self.wet_line,'total_displacement_ml':self.immersed,'sample_buoyancy_N':self.buoyancy,'sample_buoyancy_center_world_m':self.buoyancy_point.tolist(),'scale':{'raw_mass_g':self.raw,'filtered_mass_g':self.filtered,'display_mass_g':self.display,'tare_offset_g':self.tare_offset,'tare_count':self.tare_count,'tare_last_time_s':self.tare_last_time,'button_displacement_m':getattr(self,'button_displacement',0.),'stable':bool(getattr(self,'scale_stable',False)),'typical_stabilization_s':3.}}
    def sync_visuals(self):
        stage=self.r.stage
        for name,c in self.cavities.items():
            prim=UsdGeom.Mesh(stage.GetPrimAtPath(scene.BASE+'/Water/'+name));level=self.levels[name]
            if self.volumes[name]<1e-6:UsdGeom.Imageable(prim).MakeInvisible();continue
            UsdGeom.Imageable(prim).MakeVisible();v,f=c.local_mesh;points=v@level['R'].T+level['position'];tri=clipped_triangles(points,f,level['h'],cap=True);verts=tri.reshape(-1,3);prim.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)));prim.GetFaceVertexCountsAttr().Set([3]*len(tri));prim.GetFaceVertexIndicesAttr().Set(list(range(len(verts))));prim.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(prim.GetPointsAttr().Get()))
        curves=UsdGeom.BasisCurves(stage.GetPrimAtPath(scene.BASE+'/Water/Stream'));points=[];widths=[]
        for packet in self.parcels:
            p=packet['p'];old=packet['old'];distance=max(np.linalg.norm(p-old),.001);radius=min(.004,max(.0003,math.sqrt(packet['ml']*1e-6/(math.pi*distance))));points.extend([old,p]);widths.extend([2*radius]*2)
        if points:
            UsdGeom.Imageable(curves).MakeVisible();curves.GetPointsAttr().Set([Gf.Vec3f(*map(float,p)) for p in points]);curves.GetCurveVertexCountsAttr().Set([2]*(len(points)//2));curves.GetWidthsAttr().Set(widths);curves.SetWidthsInterpolation('vertex')
        else:UsdGeom.Imageable(curves).MakeInvisible()
        scale_interface.set_display_mass(stage,self.r.meta['balance']['root'],self.display)
        states=self.r.object_states()
        def matrix(s):
            q=s['quaternion_wxyz'];M=Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));M.SetTranslateOnly(Gf.Vec3d(*s['position_m']));return M
        self.cable_state=cable_visual.update(stage,self.r.meta['sample']['root'],matrix(states['sample']),matrix(states['ring']),self.r.support_height)
