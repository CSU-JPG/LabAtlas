import numpy as np
import omni.physx
from isaacsim.core.simulation_manager import SimulationManager as SM
from . import robot,scene
from .process_model import rotation

def array(x):return np.asarray(x.numpy() if hasattr(x,"numpy") else x,dtype=float)

def body_state(view):
    p,q=view.get_world_poses();v,w=view.get_velocities()
    return {"position_m":array(p).reshape(-1,3)[0].tolist(),"quaternion_wxyz":array(q).reshape(-1,4)[0].tolist(),"linear_velocity_mps":array(v).reshape(-1,3)[0].tolist(),"angular_velocity_radps":array(w).reshape(-1,3)[0].tolist()}


class State:
    def object_states(self):return {n:body_state(v) for n,v in self.body_views.items()}

    def update_contents_mass(self,name,salt_g):
        if abs(self.material_mass_cache.get(name,-1)-salt_g)<1e-12:return
        info=self.meta["objects"][name];props=info["initial_mass_properties"];empty=name.endswith("_dose");base_mass=props["empty_mass_kg"] if empty else props["mass_kg"];old=np.asarray(props["empty_center_of_mass_m"] if empty else props["center_of_mass_m"]);inertia=np.asarray(props["empty_inertia_tensor_kg_m2"] if empty else props["inertia_tensor_kg_m2"]).copy();m=float(salt_g)*.001;center=np.array([0,0,info["inner_floor_local_m"]+.0015]);
        if empty:
            fraction=float(salt_g)/self.meta["experiment"]["salt_mass_g"];center=np.asarray(info["salt_bed_center_m"]).copy();center[2]=info["inner_floor_local_m"]+(center[2]-info["inner_floor_local_m"])*fraction
        total=base_mass+m;com=(base_mass*old+m*center)/total
        for mass,position in [(base_mass,old),(m,center)]:
            d=position-com;inertia+=mass*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
        radius=.013 if empty else .025;height=max(.000401,info["salt_bed_height_m"]*float(salt_g)/self.meta["experiment"]["salt_mass_g"]) if empty else .003;inertia+=np.diag([m*(3*radius**2+height**2)/12]*2+[m*radius**2/2]);body=self.body_views[name];body.set_masses([[total]]);body.set_coms(com[None,:],[[1,0,0,0]]);body.set_inertias(inertia.reshape(1,9));self.material_mass_cache[name]=float(salt_g)

    def step(self,n=1):
        for _ in range(int(n)):
            robot.gravity_compensate(self.system,self.meta["robot"]);SM.step();self.steps+=1
            if self.model is not None:self.model.update(scene.DT)

    def read_state(self):
        objects=self.object_states();ro=objects["rod"];p=np.asarray(ro["position_m"]);r=rotation(ro["quaternion_wxyz"]);ends=r.apply(self.meta["objects"]["rod"]["endpoints_local_m"])+p
        caps=r.apply([[-.097,0,.003],[.097,0,.003]])+p;tip=caps[np.argmin(caps[:,2])]+[0,0,-.003]
        data={"objects":objects,"rod":{"endpoints_m":ends.tolist(),"tip_m":tip.tolist(),"axis_world":r.apply([1,0,0]).tolist(),"radius_m":.003},"hands":{s:body_state(v) for s,v in self.hands.items()},"physics_steps":self.steps,"time_s":self.steps*scene.DT}
        if self.model is not None:data.update(self.model.state())
        return data

    def sync_render_state(self):
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)
        if self.model is not None:self.model.sync_visuals()

