"""PhysX clock, measured poses and contact events for one continuous trial."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

import omni.physx
from isaacsim.core.api import World
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf,PhysicsSchemaTools,UsdGeom,UsdPhysics

from .hydraulics import Water, receiver_intercepts
from .kinematics import RobotModel,pose
from .scene import (CATCH_PATH,FILL_PATH,FRAME,FRAME_PATH,HANDS,PHYSICS,ROBOT_PATH,
                    TRAY_PATH,VALVE_PATH,xyz_translate)


def numpy(x):
    return np.asarray(x.numpy() if hasattr(x,"numpy") else x)


def rigid_pose(body):
    pos,rot=body.get_world_poses()
    pos,rot=numpy(pos)[0],numpy(rot)[0]
    return pos.astype(float),Rotation.from_quat(rot[[1,2,3,0]]).as_matrix()


class Contacts:
    def __init__(self):
        self.last={}
        self.recent={}
        self.step=0
        self.sub=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._report)

    def _report(self,headers,data):
        for h in headers:
            if not h.num_contact_data:
                continue
            actors=tuple(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.actor0,h.actor1))
            shapes=tuple(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1))
            self.last[actors]=self.step
            self.recent[actors]=shapes

    def with_body(self,body,hand,window=8):
        matches=set()
        for (a,b),step in self.last.items():
            if self.step-step>window:
                continue
            for x,y in ((a,b),(b,a)):
                if x.startswith(hand+"/") and (y==body or y.startswith(body+"/")):
                    matches.add(x.rsplit("/",1)[-1])
        return sorted(matches)

    def any_between(self,left,right,window=3):
        return any(self.step-n<=window and (
            (a.startswith(left) and b.startswith(right)) or (a.startswith(right) and b.startswith(left)))
            for (a,b),n in self.last.items())


class Runtime:
    def __init__(self,stage,config):
        self.stage,self.config=stage,config
        self.hz=config["physics_hz"]
        self.dt=1/self.hz
        SimulationManager.switch_physics_engine("physx")
        SimulationManager.enable_fabric(False)
        self.world=World(physics_dt=self.dt,rendering_dt=self.dt,stage_units_in_meters=1,
                         physics_prim_path=PHYSICS,set_defaults=False)
        self.model=RobotModel(stage)
        self.frame=np.asarray(config["layout"]["frame"])
        self.geo=json.loads((FRAME/"profiles.json").read_text())
        self.funnel=self.frame+np.asarray(self.geo["funnel_center_m"])
        self.outlet=self.frame+np.asarray(self.geo["outlet_m"])
        self.water=Water(self.geo,config["process"])
        self.world.reset()
        self.robot=Articulation(ROBOT_PATH)
        self.paths=[str(p) for p in self.robot.dof_paths[0]]
        self.names={p.rsplit("/",1)[-1]:i for i,p in enumerate(self.paths)}
        if len(self.paths)!=58 or len(self.names)!=58:
            raise RuntimeError(f"Reloaded articulation did not expose both seven-axis arms and 44 hand DOFs: {self.paths}")
        self.lo,self.hi=(numpy(v)[0] for v in self.robot.get_dof_limits())
        self.command=numpy(self.robot.get_dof_positions())[0].copy()
        self.fill_body=RigidPrim(FILL_PATH)
        self.catch_body=RigidPrim(CATCH_PATH)
        self.valve_body=RigidPrim(VALVE_PATH)
        self.dry_mass=float(UsdPhysics.MassAPI(stage.GetPrimAtPath(CATCH_PATH)).GetMassAttr().Get())
        self.applied_volume=[self.water.source,0.]
        self.tool={s:RigidPrim(self.model.flange(s)) for s in HANDS}
        self.source_start=xyz_translate(stage.GetPrimAtPath(FILL_PATH))
        self.receiver_start=xyz_translate(stage.GetPrimAtPath(CATCH_PATH))
        self.tray_center=xyz_translate(stage.GetPrimAtPath(TRAY_PATH))
        self.contacts=Contacts()
        self.tick=0
        self.last=None
        self.observers=[]
        self.event="initial"

    def close(self):
        self.contacts.sub=None
        self.world.stop()
        World.clear_instance()

    @property
    def time(self):
        return self.tick*self.dt

    def initial_joints(self,joints):
        assert self.tick==0
        self.command=self.joint_vector(joints)
        self.robot.set_dof_positions(self.command[None])
        self.robot.set_dof_velocities(np.zeros_like(self.command)[None])
        self.robot.set_dof_position_targets(self.command[None])

    def joint_vector(self,values):
        out=self.command.copy()
        for name,v in values.items():
            i=self.names[name]
            out[i]=np.clip(v,self.lo[i],self.hi[i])
        return out

    def measure(self):
        ps,rs=rigid_pose(self.fill_body)
        pc,rc=rigid_pose(self.catch_body)
        pv,rv=rigid_pose(self.valve_body)
        hands={s:rigid_pose(p) for s,p in self.tool.items()}
        inside=bool(np.linalg.norm(pc[:2]-self.outlet[:2])<.016 and rc[2,2]>.98
                    and pc[2]+.072 < self.outlet[2]-.002
                    and abs(pc[2]-self.frame[2]) < .006)
        return dict(source=ps,source_rotation=rs,receiver=pc,receiver_rotation=rc,
                    valve_position=pv,valve_rad=float(np.arctan2(rv[1,0],rv[0,0])),
                    receiver_catches=inside,
                    receiver_intercepts=receiver_intercepts(pc, rc, self.outlet), hands=hands)

    def step(self,process=True):
        self.contacts.step=self.tick
        self.world.step(render=False)
        self.tick+=1
        self.last=self.measure()
        if process:
            m=self.last
            self.water.step(self.dt,m["source"],m["source_rotation"],self.funnel,
                            m["valve_rad"],m["receiver_intercepts"], receiver_rotation=m["receiver_rotation"])
            for i,(body,vol) in enumerate(((self.fill_body,self.water.source),(self.catch_body,self.water.receiver))):
                if abs(vol-self.applied_volume[i])>=1e-6 or (vol < 1e-9 and self.applied_volume[i]>0):
                    body.set_masses([self.dry_mass+1000*vol])
                    self.applied_volume[i]=vol
            for observer in self.observers:
                observer()

    def hold(self,seconds,process=True):
        for _ in range(round(seconds*self.hz)):
            self.step(process)

