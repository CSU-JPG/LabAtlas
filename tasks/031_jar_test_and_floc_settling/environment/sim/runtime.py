"""Physical JLT6, native liquid model and elapsed speed qualifications."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from simbench.workcell.native_session import launch

from simbench.config.task_config import load_task_config

SIM = Path(__file__).resolve().parent


def forward(model, side, names, q):
    return model.fk(model.flange(side),dict(zip(names,q,strict=True)))


class Workcell:
    drive_profiles = {f"{side}_{mode}":f"{side.title()} hand {label}"
                      for side in ("left","right")
                      for mode,label in (("dose_grip","dose-cup grip"),("soft","gentle setting"))}

    def __init__(self,app,path,setup):
        import carb
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Usd, UsdPhysics
        from model.apparatus import CONTROLS, MIXER
        from model.contacts import Contacts
        from model.kinematics import RobotModel
        from model.plan import Planner
        from model.process import Process
        from model.robot import HANDS, PALMS, ROBOT
        from model.scene import JARS, PHYSICS, dose_sources
        from scoring import Checks

        ctx=omni.usd.get_context()
        if not ctx.open_stage(str(path)):
            raise RuntimeError(f"Cannot reload {path}")
        app.update()
        self.stage=ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        cfg=setup["source_config"]
        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        SimulationManager.switch_physics_engine("physx")
        self.world=World(physics_dt=self.dt,rendering_dt=1/24,stage_units_in_meters=1.,
                         set_defaults=False,physics_prim_path=PHYSICS)
        self.world.reset()
        carb.settings.get_settings().set_bool("/physics/updateToUsd",False)
        kinematics=RobotModel(self.stage)
        plan=Planner(self.stage,kinematics,cfg)
        self.art=Articulation(ROBOT)
        mapping={p:n for n,p in setup["joints"].items()}
        self.names=[mapping[str(p)] for p in self.art.dof_paths[0]]
        rest=plan.rest("left")|plan.rest("right")
        self.home=np.array([rest[n] for n in self.names],dtype=np.float32)
        self.target=self.home.copy()
        self.velocity=np.zeros_like(self.home)
        self.art.set_dof_positions(self.target[None])
        self.art.set_dof_velocities(self.velocity[None])
        self.art.set_dof_position_targets(self.target[None])
        self.art.set_dof_velocity_targets(self.velocity[None])
        self.kinematic_chains={s:SimpleNamespace(forward=partial(forward,kinematics,s,v["joints"]))
                               for s,v in setup["arms"].items()}
        self.doses=dose_sources(cfg["process"])
        self.paths=[*self.doses,*PALMS.values(),*(MIXER+"/"+name for name in CONTROLS),
                    MIXER+"/Station_03",MIXER+"/Station_04"]
        self.paths.extend(p for p in JARS if self.stage.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI))
        self.bodies=RigidPrim(self.paths)
        task = load_task_config(SIM.parents[1])
        self.process = Process(self.stage, cfg, relative_error_tolerance=task.relative_tolerance_for(1))
        self.contact=Contacts(self.dt)
        for _ in range(round(.55*self.hz)):
            self.world.step(render=False)
        self.latest=self.measure()
        profile=setup["dose_finger_stiffness"]
        self.values={"dose_grip":profile["ramp"],"soft":[profile["soft"]]}
        self.pending={}
        self.gains={}
        for side,hand in HANDS.items():
            self.gains[side]=[UsdPhysics.DriveAPI.Get(j,"angular").GetStiffnessAttr()
                for j in Usd.PrimRange(self.stage.GetPrimAtPath(hand))
                if j.IsA(UsdPhysics.RevoluteJoint) and any(n in j.GetName() for n in ("thumb","index_finger"))]
            if len(self.gains[side])!=8:
                raise ValueError("Unexpected dose-grip actuator grouping")
        self.checks=Checks(self.process, self.doses, self.latest, self.hz)

    def set_profile(self,profile):
        hand,mode=profile.split("_",1)
        self.pending[hand]=iter(self.values[mode])

    def measure(self):
        xyz,q=self.bodies.get_world_poses()
        r=Rotation.from_quat(q.numpy(),scalar_first=True).as_matrix()
        angular=self.bodies.get_velocities()[1].numpy()
        return dict(zip(self.paths,zip(xyz.numpy(),r,angular,strict=True),strict=True))

    def advance(self, q, dq, tick):
        from model.robot import ROBOT

        for side,it in tuple(self.pending.items()):
            value=next(it,None)
            if value is None:
                del self.pending[side]
            else:
                for attr in self.gains[side]:
                    attr.Set(value)
        if not np.array_equal(dq,self.velocity):
            self.art.set_dof_velocity_targets(dq[None])
            self.velocity=dq
        if not np.array_equal(q,self.target):
            self.art.set_dof_position_targets(q[None])
            self.target=q
        self.contact.events.clear()
        self.contact.dose_contacts.clear()
        self.world.step(render=False)
        self.latest=self.measure()
        self.process.step(self.dt,self.latest,lambda target:self.contact.force(ROBOT+"/",target)>.07)
        self.checks.observe(tick,self.latest,self.contact)

    def read(self):
        return tuple(f().numpy()[0] for f in (self.art.get_dof_positions,self.art.get_dof_velocities,self.art.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.process.render(self.latest)

    def close(self):
        self.contact.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM,seed,Workcell)

