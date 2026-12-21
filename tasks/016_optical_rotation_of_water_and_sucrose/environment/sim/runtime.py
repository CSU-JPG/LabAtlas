"""Frozen AUTOPOL workcell with measured lid, tube and touchscreen state."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from simbench.workcell.native_session import launch, open_world

SIM = Path(__file__).resolve().parent


def arm_forward(model,q):
    full=np.r_[q,np.zeros(16)]
    return model.pose(full,model.palm)


class Workcell:
    def __init__(self,app,path,setup):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import Usd
        from model.contacts import Contacts
        from model.display import Display
        from model.instrument_frames import CELLS, CELL_SEAT, LID, RACK_SEAT, SCREEN_INPUTS
        from model.kinematics import ArmModel
        from model.process import Polarimetry
        from scoring import Checks

        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        self.stage,self.world=open_world(app,path,hz=self.hz,fabric=False)
        self.art=Articulation(setup["articulation"])
        mapping={p:n for n,p in setup["joints"].items()}
        self.names=[mapping[str(p)] for p in self.art.dof_paths[0]]
        geometry=Usd.Stage.Open(str(path))
        arms={s:ArmModel(geometry,s.title()) for s in ("left","right")}
        self.kinematic_chains={s:SimpleNamespace(forward=partial(arm_forward,k)) for s,k in arms.items()}
        for _ in range(round(.7*self.hz)):
            self.world.step(render=False)
        self.home=self.art.get_dof_positions().numpy()[0].copy()
        self.paths=[LID,*CELLS.values()]
        self.bodies=RigidPrim(self.paths)
        self.tips=RigidPrim([p for arm in arms.values() for p in arm.tips.values()])
        cfg=setup["source_config"]
        origin=np.asarray(cfg["environment"]["origin_m"])
        spec=self.spec=cfg["apparatus"]
        self.instrument=origin+spec["position_m"]
        self.chamber=self.instrument+CELL_SEAT
        self.saddles={name:origin+np.asarray(x)+RACK_SEAT for name,x in spec["saddles_m"].items()}
        self.inputs={key:self.instrument+p for key,p in SCREEN_INPUTS.items()}
        self.press_last=False
        self.contact=Contacts(self.dt)
        self.process=Polarimetry(spec)
        self.display=Display(self.stage)
        self.measure()
        self.checks=Checks(spec,self.positions)

    def measure(self):
        from model.instrument_frames import CELLS
        from model.process import level_cell,valid_seat

        xyz,q=(v.numpy() for v in self.bodies.get_world_poses())
        rotation=Rotation.from_quat(q,scalar_first=True).as_matrix()
        angle=float(np.degrees(np.arctan2(rotation[0,2,1],rotation[0,1,1])))
        self.angle=angle
        self.closed=abs(angle)<=self.spec["maximum_closed_deg"]
        self.seats={}
        self.positions={}
        self.level={}
        for i,name in enumerate(CELLS,1):
            p,r=xyz[i],rotation[i]
            self.positions[name]=p
            self.level[name]=level_cell(r,self.spec)
            if valid_seat(p,r,self.chamber,self.spec):
                self.seats[name]="chamber"
            elif valid_seat(p,r,self.saddles[name],self.spec|{"cell_tolerance_m":.009}):
                self.seats[name]="saddle"
            else:
                self.seats[name]=None

    def advance(self,q,dq,tick):
        self.contact.reset()
        self.art.set_dof_position_targets(q[None])
        self.art.set_dof_velocity_targets(dq[None])
        self.world.step(render=False)
        self.measure()
        pressed = self.contact.pressed_button(self.inputs)
        press = None if self.press_last else pressed
        self.press_last=bool(pressed)
        sample=next((n for n,w in self.seats.items() if w=="chamber"),None)
        self.process.advance(tick*self.dt,self.dt,self.closed,sample,press)
        self.checks.observe(tick,self)

    def screen_clearance(self):
        points=self.tips.get_world_poses()[0].numpy()
        return float(min(np.linalg.norm(points-pos,axis=1).min() for pos in self.inputs.values()))

    def read(self):
        return tuple(f().numpy()[0] for f in (self.art.get_dof_positions,self.art.get_dof_velocities,self.art.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.display.show(self.process.display(self.closed))

    def close(self):
        self.contact.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM,seed,Workcell)

