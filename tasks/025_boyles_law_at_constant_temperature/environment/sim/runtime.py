"""Harbor workcell for the native Boyle experiment."""
from pathlib import Path
from types import SimpleNamespace
from functools import partial

import numpy as np

from simbench.workcell.native_session import launch


def build(app,path,setup):
    import omni.usd
    from isaacsim.core.experimental.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    from model import robot
    from model.trial import Trial
    from scoring import Checks

    class Workcell(Trial):
        def __init__(self):
            context=omni.usd.get_context()
            if not context.open_stage(str(path)):
                raise RuntimeError("The frozen Boyle stage could not be opened")
            while context.get_stage_loading_status()[2]:
                app.update()
            self.stage=context.get_stage()
            self.stage.SetEditTarget(self.stage.GetSessionLayer())
            cfg=setup["source_config"]
            cfg["execution"]={"physics_device":"cpu"}
            super().__init__(self.stage,cfg,setup["metadata"])
            self.timeline.pause()
            self.timeline.commit()
            by_path={p:n for n,p in setup["joints"].items()}
            self.names=[by_path[str(p)] for p in self.system.dof_paths[0]]
            self.home=np.empty(len(self.names),np.float32)
            for arm in self.arms.values():
                self.home[arm.joints]=arm.target
                self.home[arm.jaws]=robot.travel(robot.OPEN_GAP)
            self.target=self.home.copy()
            self.wrists={side:RigidPrim(robot.arm_path(side)+"/link6") for side in self.arms}
            self.kinematic_chains={side:SimpleNamespace(forward=partial(self.matrix,side)) for side in self.arms}
            self.checks=Checks(self)

        def command(self,indices,targets):
            self.system.set_dof_position_targets(targets,dof_indices=indices)

        def matrix(self,side,q):
            p,r=self.arms[side].kin.forward(q)
            m=np.eye(4)
            m[:3,3]=p
            m[:3,:3]=r.as_matrix()
            return m

        def advance(self,q,dq,tick):
            indices=np.flatnonzero(q!=self.target)
            if len(indices):
                self.command(indices.tolist(),q[indices])
            self.target=q.copy()
            force=self.air.outward_force_n
            self.piston.apply_forces_and_torques_at_pos(forces=[0.,0.,force])
            self.base.apply_forces_and_torques_at_pos(forces=[0.,0.,-force])
            self.sim.step(steps=1,update_fabric=False)
            self.tick=tick
            self.air.update(self.volume(),self.dt)
            self.gauge.advance(self.air.absolute_kpa,self.dt)
            self.checks.observe()

        def read(self):
            return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,
                         self.system.get_dof_velocities,self.system.get_dof_efforts))

        def read_hands(self):
            q=self.system.get_dof_positions().numpy()[0]
            poses,openings={},{}
            for side,view in self.wrists.items():
                p,r=(a.numpy()[0] for a in view.get_world_poses())
                p=p+Rotation.from_quat(np.roll(r,-1)).apply(robot.TCP)
                poses[side]={"position_m":p.tolist(),"quaternion_wxyz":r.tolist()}
                openings[side]=float(q[self.arms[side].jaws].sum()+robot.REST_GAP)
            return poses,openings

        def update_usd(self):
            import omni.physx

            omni.physx.get_physx_interface().update_transformations(False,True,False,False)

        def refresh_visuals(self):
            self.gauge.show()

        def close(self):
            self.timeline.stop()
            self.timeline.commit_silently()

    return Workcell()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,warm_before_physics=True)

