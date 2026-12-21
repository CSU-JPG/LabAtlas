"""Standalone solar trainer and native UR5e/Shadow controls."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import NativeSession, launch, open_world


class Workcell:
    def __init__(self,app,path,setup):
        import carb
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from model.geometry import ArmModel, TIP
        from model.trainer import APPARATUS, ARM, BUTTONS, HAND, INDEX_PATH, LED, PALM, PIVOT, Contacts, Instrument
        from scoring import Checks

        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        self.stage,self.world=open_world(app,path,hz=self.hz,fabric=True)
        self.art=Articulation(ARM)
        self.fixture=Articulation(APPARATUS)
        self.model=ArmModel(self.stage)
        native=[str(p).rsplit("/",1)[-1] for p in self.art.dof_paths[0]]
        mechanism=[str(p).rsplit("/",1)[-1] for p in self.fixture.dof_paths[0]]
        self.tilt,self.latch=(mechanism.index(n) for n in ("TiltJoint","ThumbLatchJoint"))
        self.order=[native.index(n) for n in self.model.labels]
        self.names=[n for n in native if n in setup["joints"]]
        self.active=[native.index(n) for n in self.names]
        initial=np.array([[setup["home"][n] for n in native]],dtype=np.float32)
        self.home=initial[0,self.active].copy()
        self.art.set_dof_positions(initial)
        self.art.set_dof_velocities(np.zeros_like(initial))
        self.art.set_dof_position_targets(self.home[None],dof_indices=self.active)
        self.instrument=Instrument(self.stage,setup["apparatus"]["apparatus"])
        self.button=RigidPrim(APPARATUS+"/Lamp")
        self.panel=RigidPrim(APPARATUS+"/Panel")
        self.palm=RigidPrim(PALM)
        self.index=RigidPrim(INDEX_PATH)
        self.thumb=RigidPrim(HAND+"/robot0_thdistal")
        self.origin=np.array(setup["apparatus"]["environment"]["workspace_origin_m"])
        self.rest_y=BUTTONS["Lamp"][1]+self.origin[1]
        self.tip_offset=TIP
        self.hand=HAND
        self.led=LED
        self.pivot=PIVOT
        self.contact=Contacts(self.dt)
        self.checks=Checks(setup["apparatus"]["apparatus"],self.hz)
        self.kinematic_chains={"right":SimpleNamespace(forward=self.forward)}
        self.previous_tip=None
        self.clearance=0.
        self.beam_clear=False
        for key,value in setup["render"].items():
            carb.settings.get_settings().set(key,value)

    def forward(self,q):
        from model.trainer import PALM

        actual=self.art.get_dof_positions().numpy()[0,self.order].copy()
        actual[:6]=q
        return self.model.pose(actual,PALM)

    def read(self):
        return tuple(fn().numpy()[0,self.active] for fn in (
            self.art.get_dof_positions,self.art.get_dof_velocities,self.art.get_dof_efforts))

    def read_hands(self):
        p,q=self.palm.get_world_poses()
        index=self.index.get_world_poses()[0].numpy()[0]
        thumb=self.thumb.get_world_poses()[0].numpy()[0]
        return ({"right":{"position_m":p.numpy()[0].tolist(),"quaternion_wxyz":q.numpy()[0].tolist()}},
                {"right":float(np.linalg.norm(index-thumb))})

    def advance(self,q,dq,tick):
        self.art.set_dof_position_targets(q[None],dof_indices=self.active)
        self.art.set_dof_velocity_targets(dq[None],dof_indices=self.active)
        self.advance_wait(q,dq,tick)

    def advance_wait(self,_q,_dq,tick):
        now=tick*self.dt
        self.contact.forces.clear()
        self.contact.time=now
        self.world.step(render=False)
        values={k:float(self.contact.forces[k]) for k in (
            "Lamp","Thumb","grip_ff","grip_mf","grip_rf","grip_lf","grip_th")}
        depth=float(self.button.get_world_poses()[0].numpy()[0,1]-self.rest_y)
        self.instrument.switch({"Lamp":depth},values,now)
        q=self.panel.get_world_poses()[1].numpy()[0]
        panel=Rotation.from_quat(np.roll(q,-1))
        angle=float(np.degrees(np.arccos(np.clip(panel.apply([0,0,1])@(-self.instrument.led_normal),-1,1))))
        hinge=self.fixture.get_dof_positions().numpy()[0]
        self.instrument.advance(self.dt,panel,tick%5==0)
        if tick%4==1:
            q_measured=self.art.get_dof_positions().numpy()[0,self.order]
            hand=np.concatenate([v for name,v in self.model.geometry(q_measured,self.model.hand_colliders)])-self.origin
            self.clearance=float(self.pivot[1]-.056-hand[:,1].max())
            self.beam_clear=bool(hand[:,1].max()<self.led[1]-.058 or hand[:,0].min()>self.led[0]+.058)
        p,q=self.index.get_world_poses()
        tip=p.numpy()[0]+Rotation.from_quat(np.roll(q.numpy()[0],-1)).apply(self.tip_offset)
        speed=0. if self.previous_tip is None else float(np.linalg.norm(tip-self.previous_tip)/self.dt)
        self.previous_tip=tip
        self.checks.observe(tick,dict(signed=float(-np.degrees(hinge[self.tilt])),angle_deg=angle,
            latch_m=float(hinge[self.latch]),forces=values,button_m=depth,
            panel_speed_deg_s=float(np.degrees(self.fixture.get_dof_velocities().numpy()[0,self.tilt])),
            hand_speed_m_s=speed,hand_clearance_m=self.clearance,beam_clear=self.beam_clear,
            lamp=self.instrument.lamp,voltage_v=self.instrument.voltage))

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.instrument.display(self.instrument.voltage)

    def close(self):
        self.contact.subscription=None
        self.world.stop()
        self.world.clear_instance()


class SolarSession(NativeSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The original Shadow controller preloads compliant drives at the end stops.
        for name in ("robot0_FFJ1","robot0_FFJ2","robot0_MFJ2","robot0_RFJ2","robot0_LFJ2"):
            self.joint_limits[name][0] = -.001
        self.joint_limits["robot0_THJ0"][1] = .001


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,
                  warm_before_physics=True,session_type=SolarSession)
