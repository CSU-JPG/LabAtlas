"""Native iiwa control and calibrated observation for the flame-test workcell."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import NativeSession, launch


def build(app, path, setup):
    from model.initialization import InitializedWorkcell
    from model.robot import CLOSED_GAP, OPEN_GAP
    from model.scene import LAMP, WIRE
    from model.visuals import Visuals
    from scoring import Checks

    class Workcell(InitializedWorkcell):
        def __init__(self):
            cfg = setup["source_config"]
            cfg["execution"] = {"record":True}
            cfg["video"]["approved_appearance"] = True
            super().__init__(app,path,cfg,setup["metadata"])
            by_path = {p:n for n,p in setup["joints"].items()}
            self.names = [by_path[str(p)] for p in self.arm.view.dof_paths[0]]
            self.home = np.empty(len(self.names),dtype=np.float32)
            self.home[self.arm.arm] = self.arm.target
            self.home[self.arm.jaws] = (OPEN_GAP-CLOSED_GAP)/2
            self.metadata_jaw_paths = [setup["joints"][n] for n in setup["finger_joints"]["right"]]
            self.visuals = Visuals(self.stage,LAMP,WIRE,self.meta["wick_world_m"])
            self.cobalt_view = False
            self.checks = Checks(cfg)
            self.checks.observe(self.tick,self.last,self.chemistry_state)
            self.kinematic_chains = {"right":SimpleNamespace(forward=self.forward)}

        def forward(self,q):
            point, rotation = self.arm.kinematics.forward(q)
            matrix = np.eye(4)
            matrix[:3,3],matrix[:3,:3] = point,rotation.as_matrix()
            return matrix

        def sample(self):
            geometry = self.geometry.observe(self.positions,self.quats,self.wire_velocity)
            _, gap = self.arm.current()
            tip, _ = self.arm.pose()
            pads, supported, _ = self.read_contact()
            geometry.update(pad_force_n=pads,jaw_gap_m=gap,rack_supported=supported,
                            clear_of_returned_tool=bool(np.linalg.norm(tip-self.positions[self.wire_index])>.10))
            self.last = geometry
            self.chemistry_state = self.chemistry.advance(geometry["liquid"],geometry["in_outer_flame"],
                                                          geometry["wet_fraction"])

        def advance(self,q,dq,tick):
            self.all_contacts.clear()
            self.arm.target = q[self.arm.arm]
            self.arm.gap = float(q[self.arm.jaws].sum()) + CLOSED_GAP
            self.arm.command()
            self.arm.view.set_dof_position_targets(q[self.arm.jaws]*[-1,1],dof_indices=self.arm.jaws)
            self.sim.step(steps=1,update_fabric=False)
            self.tick = tick
            InitializedWorkcell.read(self)
            self.sample()
            self.checks.observe(tick,self.last,self.chemistry_state)

        def read(self):
            return tuple(fn().numpy()[0] for fn in (self.arm.view.get_dof_positions,
                         self.arm.view.get_dof_velocities,self.arm.view.get_dof_efforts))

        def read_hands(self):
            position, rotation = self.arm.pose()
            _, gap = self.arm.current()
            return {"right":{"position_m":position.tolist(),"quaternion_wxyz":np.roll(rotation.as_quat(),1).tolist()}}, {"right":gap}

        def update_usd(self):
            from omni.physx import get_physx_interface

            get_physx_interface().update_transformations(False,True,False,False)

        def refresh_visuals(self):
            self.visuals.update(self.last,self.chemistry_state,self.tick/self.hz)
            sight = self.last["through_cobalt"]
            if (self.cobalt_view and sight and sight["loop_ray_hits_plate"] and sight["clear_rays"]>=4
                    and self.chemistry_state["na_emission"]>.006):
                self.visuals.set_sodium_transmission(self.cfg["process"]["flame"]["cobalt_sodium_band_transmission"])

        def close(self):
            self.timeline.stop()
            self.timeline.commit_silently()

    return Workcell()


class FlameSession(NativeSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from pxr import UsdPhysics

        left,right = self.workcell.metadata_jaw_paths
        limits = (UsdPhysics.PrismaticJoint.Get(self.stage,left),UsdPhysics.PrismaticJoint.Get(self.stage,right))
        self.gripper_limits["right"] = [0.,min(-limits[0].GetLowerLimitAttr().Get(),limits[1].GetUpperLimitAttr().Get())]

    def capture(self,camera,depth="none"):
        self.workcell.cobalt_view = camera == "right_arm"
        try:
            return super().capture(camera,depth)
        finally:
            self.workcell.cobalt_view = False


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,warm_before_physics=True,session_type=FlameSession)

