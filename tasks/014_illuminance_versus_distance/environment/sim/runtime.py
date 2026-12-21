"""Operate the frozen mobile robot and measure the bench with its optical sensor."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.runtime import cameras
from simbench.workcell.native_session import NativeSession, launch


class ArmChain:
    def __init__(self, control, side):
        self.control, self.side = control, side

    def forward(self, q):
        base, rotation = self.control.arm_base(self.side)
        local, local_rotation = self.control.ik[self.side].fk(q)
        transform = np.eye(4)
        transform[:3,:3],transform[:3,3] = rotation@local_rotation, base+rotation@local
        return transform


class MobileSession(NativeSession):
    def __init__(self, app, workcell, config, setup, **kwargs):
        super().__init__(app,workcell,config,setup,**kwargs)
        for wheel in setup["wheel_limits_rad_s"]:
            self.joint_limits[wheel]=[0.,0.]
        self.velocity_limits=setup["wheel_limits_rad_s"].copy()
        self.camera_specs=cameras.camera_specs(self.stage,self.cameras,set(self.cameras))

    def spec(self):
        return {**super().spec(),"instruments":{"base_x_m":"Robot base x in world metres",
            "base_y_m":"Robot base y in world metres","base_yaw_rad":"Robot base heading in world radians"}}

    def observe(self, camera=None, *, depth="none"):
        result=super().observe(camera,depth=depth)
        p,yaw=self.workcell.control.base_state()
        result["instrument"]={"base_x_m":float(p[0]),"base_y_m":float(p[1]),"base_yaw_rad":yaw}
        return result

    def step_until(self, action, stopped):
        self.workcell.action_position_names = tuple(action.get("positions_rad",{}))
        self.workcell.action_wheels = action.get("velocity_rad_s",{})
        self.workcell.action_grips = tuple(action.get("grippers_m",{}))
        return super().step_until(action,stopped)


class Workcell:
    def __init__(self, app, path, setup):
        from model.control import Control
        from model.observer import Observer
        from model.physics import Runtime

        self.rt=Runtime(app,path,setup["physics_hz"])
        self.stage=self.rt.stage
        import carb
        settings=carb.settings.get_settings()
        for key,value in setup["render_settings"].items():
            settings.set(key,value)
        self.control=Control(self.rt,setup["source_config"])
        self.control.initialize_start_state()
        self.art=self.control.arm
        self.names=self.control.names
        self.indices={n:i for i,n in enumerate(self.names)}
        self.finger_names = setup["finger_joints"]
        self.wheel_names = set(setup["wheel_limits_rad_s"])
        self.home=np.array([self.control.initial_targets[n] for n in self.names],dtype=np.float32)
        self.kinematic_chains={side:ArmChain(self.control,side) for side in setup["arms"]}
        self._temp=TemporaryDirectory(prefix="meter-displays-")
        self.observer=Observer(self.rt,self.control,setup["source_config"],screen_cache_dir=Path(self._temp.name))
        self.checks=self
        self.action_position_names=()
        self.action_wheels={}
        self.action_grips=()

    def advance(self, q, dq, tick):
        names = (*[name for name in self.action_position_names if name not in self.wheel_names],
                 *[name for side in self.action_grips for name in self.finger_names[side]])
        if names:
            indices=[self.indices[name] for name in names]
            self.art.set_dof_position_targets(q[None,indices],dof_indices=indices)
        if self.action_wheels:
            wheels=[self.indices[name] for name in self.action_wheels]
            self.art.set_dof_velocity_targets(dq[None,wheels],dof_indices=wheels)
        self.advance_wait(q,dq,tick)

    def advance_wait(self, q, dq, tick):
        self.rt.step()
        self.observer.update()

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.art.get_dof_positions,
                     self.art.get_dof_velocities,self.art.get_dof_efforts))

    def read_hands(self):
        hands,gaps={},{}
        for side in self.finger_names:
            p,rot=self.control.tcp(side)
            hands[side]={"position_m":p.tolist(),
                         "quaternion_wxyz":Rotation.from_matrix(rot).as_quat(scalar_first=True).tolist()}
            gaps[side]=self.control.grip_width(side)
        return hands,gaps

    def result(self):
        state=self.observer.state
        fields=("base_xyyaw","meter_xyz","curtain_closure_frac","meter_held","near_holder_contact",
                "far_holder_contact","arm_in_beam","body_occludes_probe","displayed_lux","t")
        observed={key:state.last[key] for key in fields} if state.last else {}
        return {"success":len(state.events)==len(state.MILESTONES),"scoring_checks":{
            key:{"passed":key in state.events,"evidence":({"status":"passed",**state.events[key]}
                 if key in state.events else {"status":"failed",**observed})}
                 for key,_ in state.MILESTONES}}

    def update_usd(self):
        self.rt.live.update_transformations(False,True,False,False)

    def refresh_visuals(self):
        pass

    def close(self):
        self.observer.close()
        self.rt.stop()
        self._temp.cleanup()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,warm_before_physics=True,session_type=MobileSession,create_new_stage=False)

