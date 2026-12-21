"""Frozen Maxwell workcell with native pin contact and cord tension."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

from simbench.workcell.native_session import launch, open_world

SIM = Path(__file__).resolve().parent


class Workcell:
    def __init__(self, app, path, setup):
        from model.apparatus import Apparatus
        from model.control import Controller
        from scoring import Checks

        cfg = setup["source_config"]
        self.stage, self.world = open_world(app,path,hz=setup["physics_hz"],fabric=False)
        self.apparatus = Apparatus(self.stage,cfg,SIM/"model",render=True)
        self.control = Controller(self.stage,cfg)
        self.art = self.control.robot
        mapping = {p:n for n,p in setup["joints"].items()}
        self.names = [mapping[p] for p in self.control.paths]
        self.home = self.control.home.copy()
        self.kinematic_chains = {side: SimpleNamespace(forward=partial(arm.forward,hand={},link=arm.palm_path))
                                 for side,arm in self.control.arms.items()}
        for _ in range(setup["source_initialization"]["settle_steps"]):
            self.advance_mechanics()
        self.checks = Checks(self.apparatus,self.control,cfg,setup["physics_hz"])

    def advance_mechanics(self):
        self.apparatus.advance_forces()
        self.world.step(render=False)
        self.apparatus.read()

    def advance(self,q,dq,tick):
        self.art.set_dof_position_targets(q[None])
        self.advance_mechanics()
        self.checks.observe(tick)

    def read(self):
        a=self.art
        return tuple(f().numpy()[0] for f in (a.get_dof_positions,a.get_dof_velocities,a.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        self.apparatus.draw_lines()

    def close(self):
        self.apparatus.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM,seed,Workcell)

