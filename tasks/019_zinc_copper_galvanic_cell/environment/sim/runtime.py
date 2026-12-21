"""Run the original PiPER drives, wire contacts and meter on one physics clock."""
from pathlib import Path

import numpy as np

from simbench.runtime.cameras import RenderChangedPhysics
from simbench.workcell.native_session import NativeSession, launch, pose


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.timeline
        import omni.usd
        from isaacsim.core.simulation_manager import SimulationManager as manager
        from model.bridge import BridgeWetting
        from model.circuit import LiveCircuit
        from model.robot import ARM, PiperControl, PiperKinematics
        from scoring import Checks

        ctx=omni.usd.get_context()
        if not ctx.open_stage(str(path)):
            raise RuntimeError("Unable to open the frozen cell")
        app.update()
        while ctx.get_stage_loading_status()[2]:
            app.update()
        self.stage=ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.timeline=omni.timeline.get_timeline_interface()
        self.manager=manager
        config=setup["apparatus"]
        LiveCircuit.prepare(self.stage)
        kin=PiperKinematics(self.stage,ARM)
        self.timeline.play()
        manager.setup_simulation(dt=1/setup["physics_hz"],device="cpu")
        manager.initialize_physics()
        manager.step(steps=1,update_fabric=False)
        self.arm=PiperControl(self.stage,ARM)
        self.arm.initialize()
        self.names=list(setup["joints"])
        self.home=np.asarray(setup["home"])
        self.observer=LiveCircuit(self.stage,config)
        self.wetting=BridgeWetting(self.stage)
        self.checks=Checks(setup["physics_hz"],config["robot"]["base_m"][2]+.088)
        self.kinematic_chains={"right":kin}
        for key,value in setup["render"].items():
            carb.settings.get_settings().set(key,value)

    def read(self):
        order=self.arm.arm+self.arm.fingers
        signs=np.array([1.,1.,1.,1.,1.,1.,1.,-1.])
        return tuple(fn().numpy()[0,order]*signs for fn in (
            self.arm.view.get_dof_positions,self.arm.view.get_dof_velocities,
            self.arm.view.get_dof_efforts))

    def read_hands(self):
        position,orientation=self.arm.tcp_pose()
        opening=float(self.read()[0][-2:].sum())
        return ({"right":{"position_m":position.tolist(),"quaternion_wxyz":orientation.as_quat(scalar_first=True).tolist()}},
                {"right":opening})

    def advance(self,q,_dq,tick):
        # The mirrored jaw is mechanically linked to the first jaw.
        self.arm.command(q[:6],float(q[6]+q[7]))
        self.advance_wait(q,_dq,tick)

    def advance_wait(self,_q,_dq,tick):
        self.observer.before_step()
        self.manager.step(steps=1,update_fabric=False)
        state=self.observer.after_step(tick)
        self.wetting.tick(tick,state["bridge_position"],state["bridge_rotation"])
        self.checks.update(state,self.wetting.masks.sum(axis=1).tolist())

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        pass

    def close(self):
        self.observer.sub=None
        self.timeline.stop()


class CellSession(NativeSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # The two physical sliders move with opposite signs. Public values are positive
        # inward-normalized travel for each mirrored side, measured from closed.
        self.gripper_limits["right"]=[0.,.035]

    def _render(self, orchestrator, subframes):
        # Reuse the source cell's zero-delta capture with its manually stepped physics.
        physics = self.workcell.manager
        tick = physics.get_num_physics_steps()
        orchestrator.step(delta_time=0.0, rt_subframes=subframes, pause_timeline=False)
        if physics.get_num_physics_steps() != tick:
            raise RenderChangedPhysics("Camera capture advanced the cell's physics")


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,
                  warm_before_physics=True,session_type=CellSession,create_new_stage=False)

