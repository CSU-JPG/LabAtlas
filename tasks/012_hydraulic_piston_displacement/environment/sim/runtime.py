"""Replay native hand drives and score the live coupled cylinders."""

from pathlib import Path

import numpy as np

from simbench.workcell.native_session import launch, open_world

I0 = np.array([0], dtype=np.int32)


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.physics.tensors
        import omni.usd
        from pxr import UsdPhysics
        from model.bench import Contacts, HydraulicBench
        from model.judge import Judge

        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        self.stage,self.world=open_world(app,path,hz=self.hz,fabric=False,play=False)
        self.world.step(render=False)
        self.view=omni.physics.tensors.create_simulation_view(
            "numpy",stage_id=omni.usd.get_context().get_stage_id())
        cfg=setup["apparatus"]
        origin=cfg["environment"]["workspace_origin_m"]
        spec=cfg["apparatus"]
        self.monitor=Contacts((origin[0]+spec["small"]["x_m"],origin[1]+spec["cylinder_y_m"]))
        self.bench=HydraulicBench(self.stage,self.view,cfg)
        self.judge=Judge(spec,self.bench.area)
        self.checks=self.judge
        self.art=self.view.create_articulation_view(setup["anchor"])
        names={p:n for n,p in setup["joints"].items()}
        self.names=[names[str(p)] for p in self.art.dof_paths[0]]
        self.home=np.array([setup["home"][n] for n in self.names],dtype=np.float32)
        self.art.set_dof_positions(self.home[None],I0)
        self.art.set_dof_velocities(np.zeros_like(self.home)[None],I0)
        self.art.set_dof_position_targets(self.home[None],I0)
        links=list(map(str,self.art.link_paths[0]))
        self.hand_slots={s:[links.index(arm["tcp"]),*(links.index(p) for p in arm["fingers"])]
                         for s,arm in setup["arms"].items()}
        self.state=self.bench.read()
        for k,v in setup["render"].items():
            carb.settings.get_settings().set(k,v)

    def read_hands(self):
        poses, openings = {}, {}
        data=self.art.get_link_transforms()[0]
        for side,(p,a,b) in self.hand_slots.items():
            frame=data[p]
            poses[side]={"position_m":frame[:3].tolist(),"quaternion_wxyz":frame[[6,3,4,5]].tolist()}
            openings[side]=float(np.linalg.norm(data[a,:3]-data[b,:3]))
        return poses,openings

    def read(self):
        return (self.art.get_dof_positions()[0],self.art.get_dof_velocities()[0],
                self.art.get_dof_projected_joint_forces()[0])

    def advance(self,q,dq,tick):
        self.art.set_dof_position_targets(q[None],I0)
        self.advance_wait(q,dq,tick)

    def advance_wait(self,_q,_dq,tick):
        self.world.step(render=False)
        self.state=self.bench.read()
        forces,self.state["contact_center_m"],_=self.monitor.drain(self.dt)
        self.judge.sample(tick*self.dt,self.dt,self.state,forces)

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.bench.draw(self.state)

    def close(self):
        self.monitor.sub=None
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,warm_before_physics=True)

