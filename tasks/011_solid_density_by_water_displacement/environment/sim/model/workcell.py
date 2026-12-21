"""Run the frozen scale, density tube and conserved water process."""

from functools import partial
from types import SimpleNamespace

import numpy as np

from model import robot, scene
from model.state import State, array, body_state
from scoring import Checks

class Workcell(State):
    def __init__(self, app, path, setup):
        from omni.kit.async_engine import run_coroutine
        from model.ik import DualArmIK

        self.meta = setup["metadata"]
        self.steps = 0
        self.model = None
        self.contacts, self.contact_history, self.contact_pairs = [], [], {}
        self.material_mass_cache = {}
        ready = run_coroutine(self.initialize(path))
        while not ready.done():
            app.update()
        ready.result()
        by_path = {p: n for n, p in setup["joints"].items()}
        self.names = [by_path[str(path)] for path in self.system.dof_paths[0]]
        self.home = self.system.get_dof_positions().numpy()[0].copy()
        self.kinematic_chains = {
            side: SimpleNamespace(forward=partial(self.forward, side)) for side in self.hands
        }
        self.kinematics = DualArmIK(self.stage, self.meta["robot"])
        self.checks = Checks(self)

    async def initialize(self, path):
        import omni.kit.app
        import omni.physx
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from pxr import UsdPhysics
        from model.process_model import ProcessModel

        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        World.clear_instance()
        SM.switch_physics_engine("physx")
        ok, reason = await omni.usd.get_context().open_stage_async(str(path))
        if not ok:
            raise RuntimeError(reason)
        self.stage = omni.usd.get_context().get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        active = [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if active != ["/World/PhysicsScene"]:
            raise ValueError(f"Unexpected physics scene: {active}")
        self.world = World(physics_dt=scene.DT, rendering_dt=1/24,
                           stage_units_in_meters=1, physics_prim_path=active[0], set_defaults=False)
        await self.world.initialize_simulation_context_async()
        self.world.get_physics_context().set_solver_type("TGS")
        SM.enable_fabric(False)
        await self.world.reset_async()
        timeline.pause()
        await omni.kit.app.get_app().next_update_async()

        setup = self.meta["robot"]
        self.system = robot.create_view(setup)
        self.body_views = {name: RigidPrim(info["root"]) for name, info in self.meta["objects"].items()}
        self.hands = {side: RigidPrim(arm["hand"]) for side, arm in setup["arms"].items()}
        self.fingers = {side: [RigidPrim(arm[key]) for key in ("left_finger","right_finger")]
                        for side, arm in setup["arms"].items()}
        target = robot.home_targets(setup)
        for side in self.hands:
            target[0,setup["indices"][side]["arm"]] = setup["initial_q_by_side"][side]
        zero = np.zeros_like(target)
        self.system.set_dof_positions(target)
        self.system.set_dof_velocities(zero)
        self.system.set_dof_position_targets(target)
        self.system.set_dof_velocity_targets(zero)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
        self.step(3 * scene.HZ)
        while self.steps < 8 * scene.HZ:
            ring = body_state(self.body_views["ring"])
            if np.linalg.norm(ring["linear_velocity_mps"]) < .001 and np.linalg.norm(ring["angular_velocity_radps"]) < .02:
                break
            self.step(120)
        self.sync_render_state()
        if np.max(np.abs(array(self.system.get_dof_positions()) - target)) > .02:
            raise RuntimeError("The frozen robot is unstable")
        self.steps = 0
        self.contacts.clear()
        self.contact_history.clear()
        self.model = ProcessModel(self)
        self.sync_render_state()

    def forward(self, side, q):
        position, rotation = self.kinematics.forward(side, q)
        frame = np.eye(4)
        frame[:3, :3] = rotation
        frame[:3, 3] = position
        return frame

    def advance(self, q, dq, tick):
        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        self.step()
        self.checks.observe(tick)

    def read(self):
        return tuple(fn().numpy()[0] for fn in (
            self.system.get_dof_positions, self.system.get_dof_velocities, self.system.get_dof_efforts))

    def read_hands(self):
        q = self.system.get_dof_positions().numpy()[0]
        poses, openings = {}, {}
        for side, hand in self.hands.items():
            position, orientation = (v.numpy()[0].tolist() for v in hand.get_world_poses())
            poses[side] = {"position_m": position, "quaternion_wxyz": orientation}
            slots = self.meta["robot"]["indices"][side]["fingers"]
            openings[side] = float(q[slots].sum())
        return poses, openings

    def update_usd(self):
        self.sync_render_state()

    def refresh_visuals(self):
        pass

    def close(self):
        self.subscription = None
        self.world.stop()
        self.world.clear_instance()

