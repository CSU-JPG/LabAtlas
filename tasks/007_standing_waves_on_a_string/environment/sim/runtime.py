"""Frozen PASCO workcell with native button, knob and string dynamics."""

import os
from pathlib import Path
import shutil

import numpy as np

from scoring import Checks
from simbench.workcell.native_session import DT, HZ, launch

SIM = Path(__file__).resolve().parent
APPARATUS = "/World/TaskObjects"
STRING_START = -.025
STRING_END = .975


class Workcell:
    def __init__(self, app, path, setup):
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import UsdGeom, UsdPhysics
        from model.waves import StandingWaveProcess

        context = omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"Cannot open the frozen stage {path}")
        for _ in range(10):
            app.update()
        self.stage = context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(f"Invalid frozen scene composition: {self.stage.GetCompositionErrors()}")
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        scenes = [p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1 or scenes[0].GetAttribute("physxScene:timeStepsPerSecond").Get() != HZ:
            raise ValueError("The frozen USD must have one 240 Hz physics scene")
        SimulationManager.switch_physics_engine("physx")
        lcd = Path(os.environ["TMPDIR"]) / "pi8127_wave_lcd.png"
        shutil.copyfile(SIM / "model/lcd_standby.png", lcd)
        self.wave = StandingWaveProcess(self.stage, APPARATUS + "/PI8127",
                                        APPARATUS + "/EX9952Bench", lcd_live_path=lcd)
        self.wave.reset()
        for _ in range(4):
            app.update()
        self.sim = SimulationContext(physics_dt=DT, rendering_dt=1 / 24,
                                     physics_prim_path=str(scenes[0].GetPath()), backend="numpy", device="cpu")
        self.sim.initialize_physics()
        self.sim.play()
        self.art = SingleArticulation(setup["articulation"])
        self.art.initialize()
        if self.art.num_dof != 34:
            raise RuntimeError("Expected 24 controlled and 10 passive joints")
        self.names = list(setup["joints"])
        index = {name: i for i, name in enumerate(self.art.dof_names)}
        self.indices = np.array([index[name] for name in self.names], dtype=np.int32)
        self.home = self.art.get_joint_positions()[self.indices].copy()
        self.cache = UsdGeom.XformCache()
        self.hands = []
        for arm in setup["arms"].values():
            root = Path(arm["fingers"][0]).parent.as_posix()
            self.hands.extend(self.stage.GetPrimAtPath(f"{root}/{name}") for name in (
                "hand_base", "thumb_distal_Link", "index_distal_Link", "middle_distal_Link"))
        self.checks = Checks()

    def read(self):
        return (self.art.get_joint_positions()[self.indices],
                self.art.get_joint_velocities()[self.indices],
                self.art.get_measured_joint_efforts(joint_indices=self.indices))

    def advance(self, q, dq, tick):
        from isaacsim.core.utils.types import ArticulationAction

        self.art.apply_action(ArticulationAction(joint_positions=q, joint_indices=self.indices))
        self.sim.step(render=False)
        state = self.wave.step(DT, update_visuals=False)
        self.checks.observe(tick, state, self.clearance)

    def clearance(self):
        self.cache.Clear()
        points = np.array([list(self.cache.GetLocalToWorldTransform(p).ExtractTranslation()) for p in self.hands])
        points[:, 0] -= np.clip(points[:, 0], STRING_START, STRING_END)
        return float(np.linalg.norm(points - [0, -2.845, 1.170], axis=1).min())

    def update_usd(self):
        pass  # The wave process reads the synchronously updated USD state at every physics tick.

    def refresh_visuals(self):
        self.wave.sync_visuals()

    def close(self):
        self.sim.stop()
        self.sim.clear_instance()


def create_session(seed):
    return launch(SIM, seed, Workcell)
