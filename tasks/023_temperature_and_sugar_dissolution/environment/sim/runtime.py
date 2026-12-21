"""Native UR5e simulation with two independently timed temperature samples."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import launch


def build(app, path, setup):
    from omni.kit.async_engine import run_coroutine

    pending = run_coroutine(initialize(app,path,setup))
    while not pending.done():
        app.update()
    return pending.result()


async def initialize(app,path,setup):
    import omni.kit.app
    import omni.physx
    import omni.timeline
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager as SM

    from model import robot
    from model.ik import UR5eIK
    from model.operations import Contacts, pose
    from model.process_model import ProcessModel
    from model.scene import HZ, DT
    from model.state import body_state
    from scoring import Checks

    class Workcell:
        def __init__(self):
            self.meta = setup["metadata"]
            self.timeline = omni.timeline.get_timeline_interface()
            self.steps = 0
            self.model = None

        async def load(self):
            context = omni.usd.get_context()
            self.timeline.stop()
            World.clear_instance()
            SM.switch_physics_engine("physx")
            ok, error = await context.open_stage_async(str(path))
            if not ok:
                raise RuntimeError(error)
            self.stage = context.get_stage()
            self.stage.SetEditTarget(self.stage.GetSessionLayer())
            self.world = World(physics_dt=DT,rendering_dt=1/24,stage_units_in_meters=1,
                               physics_prim_path="/World/PhysicsScene",set_defaults=False)
            await self.world.initialize_simulation_context_async()
            self.world.get_physics_context().set_solver_type("TGS")
            SM.enable_fabric(False)
            self.kin = UR5eIK(self.stage,self.meta["robot"])
            self.kinematic_chains = {"right":SimpleNamespace(forward=self.forward)}
            await self.world.reset_async()
            self.timeline.pause()
            await omni.kit.app.get_app().next_update_async()
            self.system = robot.create_view(self.meta["robot"])
            self.body_views = {name:RigidPrim(info["root"]) for name,info in self.meta["objects"].items()}
            self.body_views.update({name+"_"+key+"_button":RigidPrim(timer[key]["button"])
                                    for name,timer in self.meta["timers"].items() for key in ("start","seconds")})
            arm = self.meta["robot"]["arms"]["right"]
            self.hands = {"right":RigidPrim(arm["hand"])}
            self.fingers = [RigidPrim(arm[name]) for name in ("left_finger","right_finger")]
            q = robot.home_targets(self.meta["robot"])
            q[0,self.meta["robot"]["indices"]["right"]["arm"]] = self.meta["robot"]["initial_q_by_side"]["right"]
            self.system.set_dof_positions(q)
            self.system.set_dof_velocities(np.zeros_like(q))
            self.system.set_dof_position_targets(q)
            self.system.set_dof_velocity_targets(np.zeros_like(q))
            # Match the source episode's settling before any control tick is recorded.
            settling = Contacts(self)
            for _ in range(2*HZ):
                self.physics_tick()
            settling.close()
            self.steps = 0
            by_path = {p:n for n,p in setup["joints"].items()}
            self.names = [by_path[str(p)] for p in self.system.dof_paths[0]]
            self.home = q[0].copy()
            self.model = ProcessModel(self)
            self.checks = Checks(self)
            self.update_usd()
            self.refresh_visuals()
            return self

        def forward(self,q):
            point, rotation = self.kin.forward("right",q)
            matrix = np.eye(4)
            matrix[:3,3] = point + rotation @ self.meta["configuration"]["task"]["tool_tcp_m"]
            matrix[:3,:3] = rotation
            return matrix

        def physics_tick(self):
            robot.gravity_compensate(self.system,self.meta["robot"])
            SM.step()
            self.steps += 1
            if self.model is not None:
                self.model.update(DT,self.object_states())

        def advance(self,q,dq,tick):
            self.system.set_dof_position_targets(q[None,:])
            self.system.set_dof_velocity_targets(dq[None,:])
            self.physics_tick()
            self.checks.observe()

        def object_states(self):
            return {name:body_state(view) for name,view in self.body_views.items()}

        def read(self):
            return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,
                         self.system.get_dof_velocities,self.system.get_dof_efforts))

        def read_hands(self):
            p, r = pose(self.hands["right"])
            p += r.apply(self.meta["configuration"]["task"]["tool_tcp_m"])
            a,b = (pose(view)[0] for view in self.fingers)
            info = {"position_m":p.tolist(),"quaternion_wxyz":np.roll(r.as_quat(),1).tolist()}
            return {"right":info},{"right":float(np.linalg.norm(a-b))}

        def update_usd(self):
            omni.physx.get_physx_interface().update_transformations(False,True,False,False)

        def refresh_visuals(self):
            self.model.sync_visuals()

        def close(self):
            self.checks.contacts.close()
            self.timeline.stop()
            self.timeline.commit_silently()
            World.clear_instance()

    return await Workcell().load()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,warm_before_physics=True)

