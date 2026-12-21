import math
import numpy as np
from pxr import PhysicsSchemaTools
import omni.usd, omni.physx
from isaacsim.core.api import SimulationContext
from isaacsim.core.simulation_manager import SimulationManager
from .stage import WARE,DISH,LID,DOOR

class Runtime:
    def __init__(self,app,file,hz):
        self.app=app;self.hz=hz;self.steps=0;self.contacts=set();self.shape_contacts=set();self.contact_actors={}
        self.ctx=omni.usd.get_context()
        self.ctx.open_stage(str(file.resolve()))
        for _ in range(15):app.update()
        self.stage=self.ctx.get_stage()
        assert self.stage is not None and not self.stage.GetCompositionErrors()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        SimulationManager.switch_physics_engine('physx')
        SimulationManager.enable_fabric(False)
        self.sim=SimulationContext(physics_dt=1/hz,rendering_dt=1/24,stage_units_in_meters=1.,physics_prim_path='/World/Physics',backend='numpy',device='cpu')
        self.sim.initialize_physics();self.sim.play()
        self.live=omni.physx.get_physx_interface()
        self._poses={}
        self._velocities={}
        self._tracked={DISH,LID,DOOR}
        if self.stage.GetPrimAtPath(WARE): self._tracked.add(WARE)
        base='/World/R1/Asset/Geometry/base_link'
        if self.stage.GetPrimAtPath(base): self._tracked.add(base)
        self.sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.contact_callback)

    def pose(self,path):
        if path not in self._poses:
            value=self.live.get_rigidbody_transformation(path)
            if not value['ret_val']:raise RuntimeError('PhysX did not expose rigid body '+path)
            self._poses[path]=(np.array(value['position'],dtype=float),np.asarray(value['rotation'],dtype=float)[[3,0,1,2]])
        return self._poses[path]

    def velocity(self,path):
        # Velocities are differences of consecutive actual physics states in the
        # world frame. A one-time request for another body registers its history.
        self._tracked.add(path)
        if path not in self._velocities: return np.full(3,np.inf),np.full(3,np.inf)
        return self._velocities[path]

    def contact_callback(self,headers,data):
        for h in headers:
            actors=tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)))
            shapes=tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0,h.collider1)))
            if h.type==omni.physx.bindings._physx.ContactEventType.CONTACT_LOST:
                self.shape_contacts.discard(shapes);self.contact_actors.pop(shapes,None)
            else:
                self.shape_contacts.add(shapes);self.contact_actors[shapes]=actors
        self.contacts=set(self.contact_actors.values())

    def step(self):
        previous={k:self.pose(k) for k in self._tracked} if self.steps else {}
        self.sim.step(render=False);self.steps+=1
        self._poses.clear()
        for key,(p0,q0) in previous.items():
            p1,q1=self.pose(key)
            # World rotation increment q1 * conjugate(q0), shortest arc.
            w=q1@q0
            v=q0[0]*q1[1:]-q1[0]*q0[1:]-np.cross(q1[1:],q0[1:])
            if w<0: w=-w;v=-v
            norm=np.linalg.norm(v)
            omega=(2*self.hz*math.atan2(norm,w)/norm)*v if norm>1e-12 else np.zeros(3)
            self._velocities[key]=((p1-p0)*self.hz,omega)

    def stop(self):
        self.sub=None;self.sim.stop()

