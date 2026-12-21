"""Harbor adapter for physically measured centrifuge controls."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from simbench.workcell.native_session import launch, pose

SIM = Path(__file__).resolve().parent


class Workcell:
    tool_controls = {"hold_lid_open": [0., 0.]}

    def __init__(self, app, path, setup):
        import carb
        import omni.timeline
        import omni.usd
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from omni.kit.async_engine import run_coroutine
        from model.apparatus import Apparatus
        from model.mechanics import Mechanics
        from scoring import Checks

        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        timeline.set_current_time(0.)
        SM.switch_physics_engine("physx")
        carb.settings.get_settings().set("/physics/updateToUsd",True)
        context = omni.usd.get_context()
        loading = run_coroutine(context.open_stage_async(str(path)))
        while not loading.done():
            app.update()
        ok, message = loading.result()
        if not ok:
            raise RuntimeError(message)
        self.stage = context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.apparatus = Apparatus(self.stage,setup["metadata"])
        self.mechanics = Mechanics(self.apparatus)
        ready = run_coroutine(self.mechanics.initialize())
        while not ready.done():
            app.update()
        ready.result()
        timeline.pause()
        timeline.commit()
        self.hz = setup["physics_hz"]
        self.frame_stride = self.hz // 24
        self.system = self.mechanics.system
        by_path = {p:n for n,p in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.system.dof_paths[0]]
        self.home = self.mechanics.target[0].copy()
        self.kinematic_chains = {side:SimpleNamespace(forward=partial(self.apparatus.kin.hand,side))
                                 for side in setup["arms"]}
        self.hands = setup["arms"]
        self.checks = Checks(self.apparatus)

    def set_tool_control(self, _command):
        # Preserve the mechanical open hold only after the lid is already open.
        native = self.mechanics
        if not self.apparatus.process.running and abs(native.angle()+95.) <= 3.:
            native.hold_lid_open()

    def advance(self, q, dq, tick):
        from model.robot import gravity_compensate

        native = self.mechanics
        began = time.monotonic()
        if (tick-1) % self.frame_stride == 0:
            native.frame_contacts = {}
        gravity_compensate(self.system,self.apparatus.meta["robot"])
        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        native._step_physics()
        if tick % self.frame_stride == 0:
            native.target = q[None]
            native._commit_frame(began)
            self.checks.observe(tick)

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,self.system.get_dof_velocities,
                                                   self.system.get_dof_efforts))

    def read_hands(self):
        robot = self.apparatus.meta["robot"]
        q = self.system.get_dof_positions().numpy()[0]
        data = self.system._physics_articulation_view.get_link_transforms()
        links = (data.numpy() if hasattr(data,"numpy") else np.asarray(data))[0]
        poses, openings = {}, {}
        for side, i in robot["hand_link_indices"].items():
            frame = links[i]
            poses[side] = {"position_m":frame[:3].tolist(),"quaternion_wxyz":frame[[6,3,4,5]].tolist()}
            openings[side] = float(q[robot["indices"][side]["fingers"]].sum())
        return poses, openings

    def update_usd(self):
        self.mechanics.px.update_transformations(False, True, False, False)

    def refresh_visuals(self):
        self.apparatus.material.refresh_visuals(self.apparatus.process)

    def close(self):
        self.mechanics.close()
        self.mechanics.simulation.clear_instance()


def create_session(seed):
    return launch(SIM, seed, Workcell, warm_before_physics=True)

