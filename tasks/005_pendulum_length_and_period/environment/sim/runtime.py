"""Assemble the sealed pendulum episode from its frozen native simulator state."""

from pathlib import Path

import numpy as np

from simbench.workcell.native_session import NativeSession, launch, pose
from simbench.config.task_config import load_task_config


def build(app, path, setup):
    from omni.kit.async_engine import run_coroutine

    pending=run_coroutine(initialize(path,setup))
    while not pending.done():
        app.update()
    return pending.result()


async def initialize(path,setup):
    import importlib.util
    import omni.kit.app
    import omni.physx
    import omni.timeline
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from scipy.spatial.transform import Rotation

    from benchmark_score import score
    from model import robot
    from model.snapshot import _restore
    from model.validate_cable import Validator
    from phase_driver import PhaseDriver

    class Workcell:
        def __init__(self):
            self.meta=setup["metadata"]["metadata"]
            self.timeline=omni.timeline.get_timeline_interface()
            self.steps=0
            self.phase="agent_control"
            self.solvers={}

        async def load(self):
            self.timeline.stop()
            World.clear_instance()
            SM.switch_physics_engine("physx")
            context=omni.usd.get_context()
            ok,error=await context.open_stage_async(str(path))
            if not ok:
                raise RuntimeError(error)
            self.stage=context.get_stage()
            self.stage.SetEditTarget(self.stage.GetSessionLayer())
            self.world=World(physics_dt=1/self.meta["physics_hz"],rendering_dt=1/24,
                             stage_units_in_meters=1,physics_prim_path="/World/PhysicsScene",set_defaults=False)
            await self.world.initialize_simulation_context_async()
            self.world.get_physics_context().set_solver_type(self.meta["solver_numerics"]["solver_type"])
            SM.enable_fabric(False)
            await self.world.reset_async()
            self.timeline.pause()
            await omni.kit.app.get_app().next_update_async()

            self.system=robot.create_view(self.meta["robot"])
            by_path={p:n for n,p in setup["joints"].items()}
            self.names=[by_path[str(p)] for p in self.system.dof_paths[0]]
            self.finger_indices={s:self.meta["robot"]["indices"][s]["fingers"] for s in setup["arms"]}
            self.hands={s:RigidPrim(self.meta["robot"]["arms"][s]["hand"]) for s in setup["arms"]}
            mechanism_path=path.with_name("mechanism.py")
            spec=importlib.util.spec_from_file_location("pendulum_mechanism",mechanism_path)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.meta["pendulum"]["asset_directory"]=str(path.parent)
            self.meta["pendulum"]["mechanism_module"]=str(mechanism_path)
            self.mechanism=module.Mechanism(self.stage,self.meta["pendulum"]["root"])
            _restore(self.system,setup["metadata"]["robot"])
            _restore(self.mechanism.system,setup["metadata"]["mechanism"],controls=False)
            for _ in range(self.meta["physics_hz"]):
                self.physics_tick()
            self.mechanism.update_visual()
            self.home=self.system.get_dof_position_targets().numpy()[0].copy()
            self.target=self.home.copy()
            gains=setup["initial_drive_gains"]
            self.system.set_dof_gains(np.asarray(gains["stiffness"],np.float32)[None,:],
                                      np.asarray(gains["damping"],np.float32)[None,:])
            manifest=load_task_config(path.parents[3])
            self.validator=Validator(self.stage,self.meta,either_hand=True,
                                     relative_error_tolerance=manifest.relative_error_tolerance,
                                     require_release_attachment_rest=False)
            self.events=PhaseDriver(self.validator)
            self.events.observe_step(self)
            self.checks=self
            return self

        def physics_tick(self):
            self.mechanism.apply_passive()
            robot.gravity_compensate(self.system,self.meta["robot"])
            SM.step()
            self.mechanism.update_visual()

        def advance(self,q,dq,tick):
            opening={s for s,idx in self.finger_indices.items() if q[idx].mean()>self.target[idx].mean()}
            if opening:
                self.events.before_gripper_opening(self,opening)
            self.target=q.copy()
            self.system.set_dof_position_targets(q[None,:])
            self.system.set_dof_velocity_targets(dq[None,:])
            self.physics_tick()
            self.steps=tick
            self.events.observe_step(self)

        def result(self):
            raw=self.validator.finish(self)
            if raw["contact_callback_errors"]:
                raise RuntimeError("Failed to read pendulum contact evidence")
            return score(raw,turn=self.events.turn,preparations=self.events.preparations)

        def read(self):
            return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,
                         self.system.get_dof_velocities,self.system.get_dof_efforts))

        def read_hands(self):
            q=self.system.get_dof_positions().numpy()[0]
            poses,openings={},{}
            for side,hand in self.hands.items():
                p,r=(a.numpy()[0] for a in hand.get_world_poses())
                p=p+Rotation.from_quat(r,scalar_first=True).apply(robot.TCP_OFFSET)
                poses[side]={"position_m":p.tolist(),"quaternion_wxyz":r.tolist()}
                openings[side]=float(q[self.finger_indices[side]].sum())
            return poses,openings

        def solver(self,side):
            if side not in self.solvers:
                self.solvers[side]=robot.Kinematics(self.stage,self.meta["robot"],side)
            return self.solvers[side]

        def update_usd(self):
            omni.physx.get_physx_interface().update_transformations(False,True,False,False)

        def refresh_visuals(self):
            self.mechanism.update_visual()

        def close(self):
            self.validator.close()
            self.timeline.stop()
            self.timeline.commit_silently()
            World.clear_instance()

    return await Workcell().load()


class LulaSession(NativeSession):
    def kinematics(self,request):
        from model.robot import TCP_OFFSET
        from scipy.spatial.transform import Rotation

        side=request["side"]
        solver=self.workcell.solver(side)
        if request["op"]=="fk":
            position, rotation=solver.forward(request["q"])
            matrix=np.eye(4)
            matrix[:3,3]=np.asarray(position).ravel()+rotation @ TCP_OFFSET
            matrix[:3,:3]=rotation
            return {"pose":pose(matrix)}
        goal=request["pose"]
        rotation=Rotation.from_quat(goal["quaternion_wxyz"],scalar_first=True)
        hand=np.asarray(goal["position_m"])-rotation.apply(TCP_OFFSET)
        solution, ok=solver.solve(hand,rotation.as_quat(scalar_first=True),request.get("seed"))
        if not ok or not all(self.joint_limits[n][0]<=q<=self.joint_limits[n][1]
                             for n,q in zip(self.arms[side]["joints"],solution,strict=True)):
            return {"ok":False}
        return {"ok":True,"q":solution.tolist()}


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,warm_before_physics=True,session_type=LulaSession)

