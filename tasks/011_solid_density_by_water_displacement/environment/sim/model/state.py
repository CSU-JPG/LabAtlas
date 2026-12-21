import numpy as np
from scipy.spatial.transform import Rotation
import omni.physx
from pxr import PhysicsSchemaTools
from omni.physx.bindings._physx import ContactEventType
from isaacsim.core.simulation_manager import SimulationManager as SM
from . import scene, robot
from .process_model import rotation

def array(x):return np.asarray(x.numpy() if hasattr(x,"numpy") else x,dtype=float)

def body_state(view):
    p,q=view.get_world_poses();v,w=view.get_velocities()
    return {"position_m":array(p).reshape(-1,3)[0].tolist(),"quaternion_wxyz":array(q).reshape(-1,4)[0].tolist(),"linear_velocity_mps":array(v).reshape(-1,3)[0].tolist(),"angular_velocity_radps":array(w).reshape(-1,3)[0].tolist()}


class State:
    def _on_contacts(self,headers,data):
        for h in headers:
            a,b=[str(PhysicsSchemaTools.intToSdfPath(getattr(h,k))) for k in ('actor0','actor1')]
            if not any(x.startswith((scene.BASE,'/World/DualArm')) for x in (a,b)):continue
            c,d=[str(PhysicsSchemaTools.intToSdfPath(getattr(h,k,getattr(h,'actor'+k[-1])))) for k in ('collider0','collider1')];key=tuple(sorted((c,d)));impulse=np.zeros(3)
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):impulse+=np.asarray(data[i].impulse,float)
            row={'time_s':self.steps*scene.DT,'actor0':a,'actor1':b,'collider0':c,'collider1':d,'impulse_Ns':impulse.tolist(),'event_type':str(h.type)}
            if h.type==ContactEventType.CONTACT_LOST:self.contact_pairs.pop(key,None)
            elif h.num_contact_data:self.contact_pairs[key]=row
            self.contacts.append(row);self.contact_history.append(row)
        if len(self.contact_history)>5000:self.contact_history=self.contact_history[-5000:]

    def object_states(self):return {n:body_state(v) for n,v in self.body_views.items()}

    def support_height(self,x,y):
        z=float(self.meta["task_frame_translation_m"][2]);t=np.array(self.meta['tray']['position_m'])
        if abs(x-t[0])<.09 and abs(y-t[1])<.06:z=max(z,t[2]+self.meta['tray']['inner_floor_z_m'])
        base=np.array(self.meta['objects']['balance']['home_position_m'])
        over_balance=abs(x-base[0])<.085 and abs(y-base[1])<.118
        over_tray=abs(x-t[0])<.092 and abs(y-t[1])<.062
        if not (over_balance or over_tray):return z
        heights=[z];root=self.meta["balance"]["root"]+"/Base";tray=self.meta["tray"]["root"]
        def report(hit):
            # In6.2 raycast_all reports RaycastHit objects; closest uses a dict.
            if str(hit.rigid_body)==root or str(hit.collision).startswith(tray+"/"):heights.append(float(hit.position[2]))
            return True
        query=omni.physx.get_physx_scene_query_interface()
        # Include real tray rim and shell surfaces across finite cord spacing.
        for ox,oy in ((0,0),(.0015,0),(-.0015,0),(0,.0015),(0,-.0015),(.0015,.0015),(.0015,-.0015),(-.0015,.0015),(-.0015,-.0015)):
            query.raycast_all((float(x+ox),float(y+oy),float(base[2]+.10)),(0,0,-1),.12,report,True)
        # One cord radius covers submillimeter rim facets between visual samples.
        return max(heights)+.00025

    def update_water_mass(self,name,volume_ml,center):
        cached=self.material_mass_cache.get(name);center=np.asarray(center,float)
        if cached is not None and abs(cached[0]-volume_ml)<.0001 and np.linalg.norm(cached[1]-center)<1e-7:return
        info=self.meta['objects'][name];props=info['initial_mass_properties'];base=float(props['empty_mass_kg']);old=np.asarray(props['empty_center_of_mass_m']);m=volume_ml*self.meta['experiment']['water_density_kg_m3']*1e-6;center=np.asarray(center);total=base+m;com=(base*old+m*center)/total;inertia=np.asarray(props['empty_inertia_tensor_kg_m2']).copy()
        for mass,p in [(base,old),(m,center)]:
            d=p-com;inertia+=mass*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
        radius=info['opening_radius_m'];height=max(0.,2*(center[2]-info['inner_floor_local_m']));inertia+=np.diag([m*(3*radius**2+height**2)/12]*2+[m*radius**2/2]);body=self.body_views[name];body.set_masses([[total]]);body.set_coms(com[None,:],[[1,0,0,0]]);body.set_inertias(inertia.reshape(1,9));self.material_mass_cache[name]=(float(volume_ml),center.copy())

    def step(self,n=1):
        for _ in range(int(n)):
            self.contacts=[];robot.gravity_compensate(self.system,self.meta['robot']);SM.step();self.steps+=1
            if self.model is not None:self.model.update(scene.DT)

    def read_state(self):
        objects=self.object_states();sample=objects['sample'];R=rotation(sample['quaternion_wxyz']);vertices=np.concatenate([np.asarray(m['points_m']) for m in self.meta['sample']['metal_meshes']]);world=R.apply(vertices)+sample['position_m'];ring=objects['ring'];rr=rotation(ring['quaternion_wxyz']).as_matrix();up=rr[2,:2];up=up/max(np.linalg.norm(up),1e-12) if np.linalg.norm(up)>1e-8 else np.array([0.,1.]);grasp=np.asarray(ring['position_m'])+rr@np.r_[.0111125*up,0.]
        data={'objects':objects,'hands':{s:body_state(v) for s,v in self.hands.items()},'physics_steps':self.steps,'time_s':self.steps*scene.DT,'contacts':list(self.contacts),'sample_geometry':{'lowest_world_z_m':float(world[:,2].min()),'highest_world_z_m':float(world[:,2].max()),'ring_upper_arc_center_world_m':grasp.tolist(),'body_grasp_world_m':(R.apply(self.meta['objects']['sample']['grip_local_m'])+sample['position_m']).tolist()}}
        if self.model is not None:data.update(self.model.state());data['sample_geometry']['top_immersion_m']=data['water']['cylinder']['free_surface_world_z_m']-float(world[:,2].max())
        return data

    def sync_render_state(self):
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)
        if self.model is not None:self.model.sync_visuals()
