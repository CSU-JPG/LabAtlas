"""Connect the frozen bell-jar model to the Harbor robot and scoring APIs."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import launch, open_world
from simbench.config.task_config import load_task_config


class Workcell:
    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from model.apparatus import Breathing, world_sample
        from model.judge import Contacts, Judge
        from model.kinematics import ArmModel
        from model.robot import ROOT

        self.stage, self.world = open_world(app, path, hz=setup["physics_hz"], fabric=False, play=False)
        self.art = Articulation(ROOT)
        self.names = [str(p).rsplit("/", 1)[-1] for p in self.art.dof_paths[0]]
        model = ArmModel(self.stage)
        self.arm = model
        self.fingertip = RigidPrim(model.tips["fingertip"])
        self.hand = RigidPrim([model.palm, model.tips["fingertip"], model.tips["thumb_fingertip"]])
        self.dt = 1 / setup["physics_hz"]
        for _ in range(round(.65 / self.dt)):
            self.world.step(render=False)
        self.home = self.art.get_dof_positions().numpy()[0].copy()
        self.slot_indices = [self.names.index(model.by_slot[j].path.rsplit("/", 1)[-1]) for j in range(23)]
        self.kinematic_chains = {"right": SimpleNamespace(forward=self.forward)}
        bell, self.travel = world_sample(self.stage)
        self.process = Breathing(self.stage, setup["apparatus"]["stroke_m"])
        self.contact = Contacts(self.dt)
        tolerance_mm = load_task_config(path.parents[3]).absolute_tolerance_in("mm")
        self.judge = Judge(setup, bell[:3, 3], self.dt, tolerance_mm / 1000)

    def forward(self, arm):
        return self.arm.pose(np.r_[arm, np.zeros(16)], self.arm.palm)

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.art.get_dof_positions, self.art.get_dof_velocities,
                                               self.art.get_dof_efforts))

    def read_hands(self):
        p, r = (v.numpy() for v in self.hand.get_world_poses())
        gap = np.linalg.norm(p[1] - p[2])
        return {"right": {"position_m": p[0].tolist(), "quaternion_wxyz": r[0].tolist()}}, {"right": float(gap)}

    def advance(self, q, dq, tick):
        from model.apparatus import world_sample

        self.contact.events.clear()
        self.art.set_dof_position_targets(q[None])
        self.art.set_dof_velocity_targets(dq[None])
        self.world.step(render=False)
        bell, self.travel = world_sample(self.stage)
        inflation = self.process.advance(self.travel, self.dt)
        positions, attitudes = self.fingertip.get_world_poses()
        rotation = Rotation.from_quat(attitudes.numpy()[0], scalar_first=True)
        tip = positions.numpy()[0] + rotation.apply(self.arm.tip_points["fingertip"])
        tracking = float(np.max(np.abs(self.art.get_dof_positions().numpy()[0] - q)))
        self.judge.sample(tick * self.dt, bell, self.travel, inflation, self.contact, tip, tracking)

    def update_usd(self):
        pass

    def refresh_visuals(self):
        self.process.refresh_meshes(self.travel)

    def close(self):
        from isaacsim.core.api import World

        self.contact.close()
        self.world.stop()
        World.clear_instance()


class Evaluation:
    def __init__(self, cell):
        self.cell = cell

    def result(self):
        return self.cell.judge.result()


def build(app, path, setup):
    cell = Workcell(app, path, setup)
    cell.checks = Evaluation(cell)
    return cell


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True, create_new_stage=False)

