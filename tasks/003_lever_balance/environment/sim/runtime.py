"""Replay the approved equipment-bay lever from its frozen physical initial state."""
import numpy as np
from pathlib import Path

from simbench.workcell.native_session import NativeSession, launch, pose
from simbench.config.task_config import load_task_config


def build(app,path,setup):
    from omni.kit.async_engine import run_coroutine
    pending=run_coroutine(Workcell.from_scene(path,setup))
    while not pending.done():
        app.update()
    return pending.result()


class Workcell:
    @classmethod
    async def from_scene(cls,path,setup):
        import carb
        import omni.physx
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from model import scene
        from model.bindings import Expert, contact_callback, verify_native_hook_materials
        from model.physical_checks import PhysicalChecks

        self=cls()
        self.timeline=omni.timeline.get_timeline_interface()
        self.timeline.stop()
        World.clear_instance()
        SM.switch_physics_engine("physx")
        context=omni.usd.get_context()
        ok,error=await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Unable to open frozen lever scene: {error}")
        self.stage=context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        meta=setup["metadata"]
        scene.START=(np.asarray(meta["task_frame_translation_m"])+[[-.065,0,.0142],[.065,0,.0142]]).tolist()
        self.world=World(physics_dt=scene.DT,rendering_dt=1/24,
                         stage_units_in_meters=1,physics_prim_path=scene.PHYSICS_SCENE_PATH)
        await self.world.initialize_simulation_context_async()
        SM.enable_fabric(False)
        await self.world.reset_async()
        self.timeline.pause()
        self.expert=Expert(meta["robot"])
        self.expert.init()
        verify_native_hook_materials(meta,self.expert)
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
            contact_callback(self.expert))
        self.timeline.commit()
        self.system=self.expert.system
        self.home=self.system.get_dof_positions().numpy()[0].copy()
        names={p:n for n,p in setup["joints"].items()}
        self.names=[names[str(p)] for p in self.system.dof_paths[0]]
        config = load_task_config(Path(__file__).resolve().parents[2])
        self.checks = PhysicalChecks(self.stage, self.expert, beam_limit_deg=meta["beam_limit_deg"],
                                     relative_error_tolerance=config.relative_error_tolerance)
        self.lula=None
        for key,value in setup["render"].items():
            carb.settings.get_settings().set(key,value)
        return self

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,self.system.get_dof_velocities,
                                                  self.system.get_dof_efforts))

    def read_hands(self):
        from model.bindings import state
        q=self.system.get_dof_positions().numpy()[0]
        poses, openings={},{}
        for i,side in enumerate(("left","right")):
            p,r=state(self.expert.hands[i])
            poses[side]={"position_m":p.tolist(),"quaternion_wxyz":r.tolist()}
            openings[side]=float(q[self.expert.finger_indices[i]].sum())
        return poses,openings

    def advance(self,q,dq,tick):
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from model.robot import gravity_compensate
        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        gravity_compensate(self.system,self.expert.metadata)
        SM.step()
        self.expert.steps=tick
        self.checks.observe()

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        pass

    def close(self):
        from isaacsim.core.api import World
        self.subscription=None
        self.timeline.stop()
        self.timeline.commit_silently()
        World.clear_instance()


class LeverSession(NativeSession):
    def kinematics(self,request):
        from model.ik import DualArmIK

        cell=self.workcell
        if cell.lula is None:
            cell.lula=DualArmIK(cell.stage,cell.expert.metadata)
        side=request["side"]
        if request["op"]=="fk":
            position, rotation=cell.lula.forward(side,request["q"])
            transform=np.eye(4)
            transform[:3,:3]=rotation
            transform[:3,3]=np.asarray(position).ravel()
            return {"pose":pose(transform)}
        goal=request["pose"]
        seed=request.get("seed")
        if seed is None:
            indices=cell.expert.metadata["indices"][side]["arm"]
            seed=cell.system.get_dof_positions().numpy()[0,indices]
        q, ok=cell.lula.solve(side,goal["position_m"],goal["quaternion_wxyz"],seed)
        return {"ok":True,"q":q.tolist()} if ok else {"ok":False}


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,
                  warm_before_physics=True,session_type=LeverSession,create_new_stage=False)

