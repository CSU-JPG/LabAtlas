"""Frozen syringe experiment operated by native articulation targets."""
from pathlib import Path
import numpy as np

from simbench.workcell.native_session import launch, open_world


class Workcell:
    def __init__(self, app, path, setup):
        import omni.physics.tensors
        import omni.usd
        from model.contact import ContactMonitor
        from model.judge import Judge
        from model.process_model import GasReactionProcess
        from model.scene import ANCHOR

        self.stage,self.world=open_world(app,path,hz=240,fabric=False,play=False)
        self.world.step(render=False)
        self._sim = omni.physics.tensors.create_simulation_view("numpy",stage_id=omni.usd.get_context().get_stage_id())
        self.art = self._sim.create_articulation_view(ANCHOR)
        mapping={p:n for n,p in setup["joints"].items()}
        self.names=[mapping[str(p)] for p in self.art.dof_paths[0]]
        cfg=setup["source_config"]
        self.process=GasReactionProcess(self.stage,self._sim,cfg)
        self.contact=ContactMonitor()
        self.judge=Judge(cfg)
        self.checks=self
        self.state=self.process.read_state()
        self.home=np.asarray([setup["home"][n] for n in self.names],dtype=np.float32)
        self.index=np.array([0],dtype=np.int32)
        self.art.set_dof_positions(self.home[None],self.index)
        self.art.set_dof_velocities(np.zeros_like(self.home[None]),self.index)
        self.art.set_dof_position_targets(self.home[None],self.index)
        tracks=[[arm["tcp"],*arm["fingers"]] for arm in setup["arms"].values()]
        self.sides=tuple(setup["arms"])
        paths=list(map(str,self.art.link_paths[0]))
        self.links=[[paths.index(p) for p in group] for group in tracks]

    def advance(self,q,dq,tick):
        self.art.set_dof_position_targets(q[None],self.index)
        self._advance_physics(tick)

    def advance_wait(self,q,dq,tick):
        self._advance_physics(tick)

    def _advance_physics(self,tick):
        self.world.step(render=False)
        contacts=self.contact.drain(1/240)
        if tick <= 60:
            return
        t=(tick-61)/240
        self.state=self.process.step(1/240,t)
        self.judge.sample(1/240,t,self.state,contacts)

    def read(self):
        return self.art.get_dof_positions()[0],self.art.get_dof_velocities()[0],self.art.get_dof_projected_joint_forces()[0]

    def read_hands(self):
        poses,openings={},{}
        links=self.art.get_link_transforms()[0]
        for side,(hand,thumb,index) in zip(self.sides,self.links,strict=True):
            row=links[hand]
            poses[side]={"position_m":row[:3].tolist(),"quaternion_wxyz":row[[6,3,4,5]].tolist()}
            openings[side]=float(np.linalg.norm(links[thumb,:3]-links[index,:3]))
        return poses,openings

    def result(self):
        return self.judge.result(self.state)

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        pass

    def close(self):
        self.contact.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,warm_before_physics=True)

