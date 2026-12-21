"""PhysX stepping and actual body/contact measurements for the M6 workstation."""
import numpy as np
import omni.kit.app
import omni.physx
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import PhysicsSchemaTools,PhysxSchema
from scipy.spatial.transform import Rotation

from .kinematics import Kinematics
ROBOT = "/World/M6"

def array(value):
    return np.asarray(value.numpy() if hasattr(value,"numpy") else value,dtype=float)

def moving_pose(body):
    p,q=body.get_world_poses()
    return array(p).reshape(-1,3)[0],Rotation.from_quat(np.roll(array(q).reshape(-1,4)[0],-1))

class Runtime:
    async def initialize(self, path, metadata, cfg):
        self.hz=cfg["experiment"]["physics_hz"]
        self.dt=1/self.hz
        self.steps=0
        self.config=cfg
        self.meta=metadata
        self.contacts={}
        self.contact_shapes={}
        self.flask_pad_contacts={}
        self.wash_path=metadata["objects"]["wash"]["path"]
        self.wash_pads=[]
        self.report_error=None
        SimulationManager.switch_physics_engine("physx")
        ok,error=await omni.usd.get_context().open_stage_async(str(path))
        if not ok:
            raise RuntimeError(error)
        self.stage=omni.usd.get_context().get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.world=World(physics_dt=self.dt,rendering_dt=1/24,stage_units_in_meters=1,
                         physics_prim_path="/World/PhysicsScene",set_defaults=False)
        await self.world.initialize_simulation_context_async()
        SimulationManager.enable_fabric(False)
        self.kin=Kinematics(self.stage)
        await self.world.reset_async()
        omni.timeline.get_timeline_interface().pause()
        await omni.kit.app.get_app().next_update_async()
        self.robot=Articulation(ROBOT)
        self.wrist=RigidPrim(self.kin.wrist)
        self.bodies={key:RigidPrim(x["path"]) for key,x in metadata["objects"].items()
                     if key not in {"stand","rests","rod_rest","funnel_stand_park"}}
        self.names=list(self.robot.dof_names)
        self.arm=[self.names.index(x.name) for x in self.kin.moving]
        self.digits={key:[self.names.index(j.name) for j in joints] for key,joints in self.kin.digit_joints.items()}
        self.initial=array(self.robot.get_dof_positions()).reshape(-1)
        self.target=self.initial.copy()
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.report)
        return self

    def report(self, headers, data):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                a,b=[str(PhysicsSchemaTools.intToSdfPath(getattr(h,k))) for k in ("actor0","actor1")]
                impulse=sum(float(np.linalg.norm(data[j].impulse)) for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
                if impulse > 1e-9:
                    pair=tuple(sorted((a,b)))
                    self.contacts[pair]=(self.steps,impulse)
                    if (self.config["layout"].get("flask_measure_neck_opposition")
                            and self.meta["objects"]["flask"]["path"] in pair
                            and any("/Hand/r_" in part for part in pair)):
                        patch=max((data[j] for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data)),
                                  key=lambda point:float(np.linalg.norm(point.impulse)))
                        if hasattr(patch,"position"):
                            self.flask_pad_contacts[pair]=(self.steps,impulse,tuple(patch.position))
                    if all(hasattr(h,key) for key in ("collider0","collider1")):
                        shapes=tuple(str(PhysicsSchemaTools.intToSdfPath(getattr(h,key)))
                                     for key in ("collider0","collider1"))
                        self.contact_shapes[pair]=shapes
                        if a == self.wash_path:
                            self.report_wash_pad(shapes[0], b, h, data)
                        elif b == self.wash_path:
                            self.report_wash_pad(shapes[1], a, h, data)
        except Exception as e:
            self.report_error=repr(e)

    def report_wash_pad(self, collider, actor, header, data):
        if not collider.rsplit("/", 1)[-1].startswith("Body_Barrel_") or "/Hand/r_" not in actor:
            return
        digit = next((name for name in self.digits if "/Hand/r_" + name + "_" in actor), None)
        if digit is None:
            return
        start = header.contact_data_offset
        for index in range(start, start + header.num_contact_data):
            point = data[index]
            force = abs(float(np.dot(point.impulse, point.normal))) / self.dt
            if force > 0:
                self.wash_pads.append((digit, actor, force, tuple(point.position)))

    def support_contact(self,name,support,max_steps=2):
        body=self.meta["objects"][name]["path"]
        for pair,(step,_) in self.contacts.items():
            if self.steps-step>max_steps or body not in pair:
                continue
            if support in pair or support in self.contact_shapes.get(pair,()):
                return True
        return False

    def resting_on(self,name,support):
        if not self.support_contact(name,support,max_steps=round(2.*self.hz)):
            return False
        linear,angular=self.bodies[name].get_velocities()
        return bool(np.linalg.norm(array(linear)) < .004 and np.linalg.norm(array(angular)) < .065)

    def opposed_flask_pads(self,seconds=.035):
        """Read distinct thumb and opposing neck contacts on the actual glass."""
        center,attitude=self.pose("flask")
        cutoff=self.steps-round(seconds*self.hz)
        patches={}
        for pair,(step,impulse,point) in self.flask_pad_contacts.items():
            if step<cutoff or impulse/self.dt<.30:
                continue
            local=attitude.inv().apply(np.asarray(point)-center)
            radial=np.linalg.norm(local[:2])
            if not (.076<local[2]<.172 and radial>.003):
                continue
            for digit in self.digits:
                if any("/Hand/r_"+digit+"_" in body for body in pair):
                    old=patches.get(digit)
                    if old is None or old[0]<impulse:
                        patches[digit]=(impulse,local[:2]/radial)
        if "thumb" not in patches:
            return None
        thumb=patches["thumb"][1]
        supported=[(float(radial@thumb),digit) for digit,(_,radial) in patches.items() if digit!="thumb"]
        return min(supported,default=None)

    def step(self):
        targets=self.target[None].astype(np.float32)
        self.robot.set_dof_position_targets(targets)
        self.wash_pads.clear()
        SimulationManager.step()
        self.steps+=1
        if self.report_error:
            raise RuntimeError(self.report_error)

    def settle(self,seconds):
        for _ in range(round(seconds*self.hz)):
            self.step()

    def set_initial_arm(self, q):
        self.target[self.arm]=q
        self.robot.set_dof_positions(self.target[None].astype(np.float32))
        self.robot.set_dof_velocities(np.zeros((1,len(self.names)),np.float32))

    def set_finishing_contact_iterations(self,iterations):
        for name in ("flask","stopper"):
            prim=self.stage.GetPrimAtPath(self.meta["objects"][name]["path"])
            api=PhysxSchema.PhysxRigidBodyAPI(prim)
            position=api.GetSolverPositionIterationCountAttr()
            velocity=api.GetSolverVelocityIterationCountAttr()
            original=(position.Get(),velocity.Get())
            position.Set(iterations[0])
            velocity.Set(iterations[1])
            print("FINISHING_CONTACT_ITERATIONS",name,original,(position.Get(),velocity.Get()),flush=True)

    def contact_fingers(self, key, seconds=.05):
        part=self.meta["objects"][key]["path"]
        recent=self.steps-round(seconds*self.hz)
        fingers={}
        for pair,(step,impulse) in self.contacts.items():
            if step<recent or part not in pair:
                continue
            other=pair[1] if pair[0]==part else pair[0]
            for digit in self.digits:
                if "/Hand/r_"+digit+"_" in other:
                    fingers[digit]=max(fingers.get(digit,0),impulse/self.dt)
        return fingers


    def read_poses(self):
        p, q = self.readout.get_world_poses()
        self.positions = array(p)
        self.rotations = Rotation.from_quat(array(q), scalar_first=True)

    def pose(self, item):
        i = self.readout_order[item]
        return self.positions[i], self.rotations[i]

