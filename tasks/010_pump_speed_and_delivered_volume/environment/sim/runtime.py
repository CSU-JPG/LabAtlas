"""Run the native timed pump and measure liquid captured by the two cylinders."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import launch

SIM = Path(__file__).resolve().parent


def forward(model, side, names, q):
    return model.fk(model.flange(side), dict(zip(names,q,strict=True)))


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager
        from model.contacts import Contacts
        from model.display import Display
        from model.kinematics import RobotModel
        from model.motion import Motion
        from model.process import BUTTON, ENCODER, ROTOR, Liquids, Pump
        from model.robot import PALMS, ROBOT
        from model.scene import CUPS, PHYSICS
        from scoring import Checks

        context=omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"Cannot open {path}")
        app.update()
        self.stage=context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        cfg=setup["source_config"]
        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        SimulationManager.switch_physics_engine("physx")
        SimulationManager.enable_fabric(False)
        carb.settings.get_settings().set_bool("/physics/updateToUsd",True)
        self.world=World(physics_dt=self.dt,rendering_dt=1/24,stage_units_in_meters=1,
                         set_defaults=False,physics_prim_path=PHYSICS)
        self.world.reset()
        model=RobotModel(self.stage)
        motion=Motion(model,cfg)
        self.art=Articulation(ROBOT)
        by_path={p:n for n,p in setup["joints"].items()}
        self.names=[by_path[str(p)] for p in self.art.dof_paths[0]]
        idle=motion.idle["left"] | motion.idle["right"]
        self.home=np.array([idle[n] for n in self.names],dtype=np.float32)
        self.art.set_dof_positions(self.home[None])
        self.art.set_dof_velocities(np.zeros_like(self.home)[None])
        self.art.set_dof_position_targets(self.home[None])
        self.art.set_dof_velocity_targets(np.zeros_like(self.home)[None])
        self.kinematic_chains={side:SimpleNamespace(forward=partial(forward,model,side,arm["joints"]))
                               for side,arm in setup["arms"].items()}
        self.paths=(*CUPS,BUTTON,ENCODER,ROTOR,*PALMS.values())
        self.bodies=RigidPrim(self.paths)
        self.contacts=Contacts(self.dt)
        self.settle(.55)
        vessels=RigidPrim(CUPS)
        initial=np.asarray(cfg["environment"]["workspace_origin_m"])+cfg["layout"]["cylinders_m"]
        yaw=Rotation.from_euler("z",cfg["layout"]["cylinder_yaw_deg"],degrees=True).as_quat(scalar_first=True)
        vessels.set_world_poses(positions=initial,orientations=np.tile(yaw,(2,1)))
        vessels.set_velocities(np.zeros((2,3)),np.zeros((2,3)))
        self.settle(.65)
        state=self.measure()
        self.pump=Pump(self.stage,cfg,state)
        self.display=Display(self.stage,cfg["process"]["ml_per_rev"])
        self.liquid=Liquids(self.stage,cfg)
        self.checks=Checks(self.pump,cfg,self.hz)

    def settle(self, seconds):
        for _ in range(round(seconds*self.hz)):
            self.contacts.events.clear()
            self.world.step(render=False)

    def measure(self):
        p,q=(a.numpy() for a in self.bodies.get_world_poses())
        w=self.bodies.get_velocities()[1].numpy()
        r=Rotation.from_quat(q,scalar_first=True).as_matrix()
        return dict(zip(self.paths,zip(p,r,w,strict=True),strict=True))

    def advance(self,q,dq,tick):
        self.art.set_dof_position_targets(q[None])
        self.art.set_dof_velocity_targets(dq[None])
        self.contacts.events.clear()
        self.contacts.cylinder_contacts.clear()
        self.world.step(render=False)
        state=self.measure()
        self.pump.update(self.dt,state,self.contacts)
        self.checks.observe(tick,state,self.contacts)

    def read(self):
        return tuple(f().numpy()[0] for f in (self.art.get_dof_positions,self.art.get_dof_velocities,self.art.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        p=self.pump
        active=p.end is not None
        ready=not p.runs or p.rpm!=p.runs[-1]["setpoint_rpm"]
        clock=max(0.,p.end-p.t) if active else p.cfg["duration_s"] if ready else 0.
        self.display.update(p.rpm,clock,active)
        self.liquid.update(p.volumes,p.source,p)

    def close(self):
        self.contacts.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM,seed,Workcell)

