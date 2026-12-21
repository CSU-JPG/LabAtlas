"""Drive a frozen dual-Panda workcell with independently bounded grippers."""

import numpy as np

from .native_session import DT, HZ, PandaWorkcell


class PrismaticPandaWorkcell(PandaWorkcell):
    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import Articulation
        from omni.kit.async_engine import run_coroutine

        future = run_coroutine(self._open_stage(path))
        while not future.done():
            app.update()
        future.result()
        self.art = Articulation(setup["articulation"])
        by_path = {path: name for name, path in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.art.dof_paths[0]]
        indices = {name: i for i, name in enumerate(self.names)}
        self.fingers = {side: [indices[n] for n in pair] for side, pair in setup["finger_joints"].items()}
        self.arm_indices = [indices[name] for arm in setup["arms"].values() for name in arm["joints"]]
        self.arm_caps = np.tile([87.] * 4 + [12.] * 3, len(setup["arms"]))
        self.profiles = setup["profiles"]
        self.drive_profiles = {name: row["description"] for name, row in self.profiles.items()}
        self.profile = setup["default_profile"]
        self.gains = tuple(a.numpy().copy() for a in self.art.get_dof_gains())
        self.names_to_indices = indices

        q = np.array([[setup["home"][name] for name in self.names]], dtype=np.float32)
        self.art.set_dof_positions(q)
        self.art.set_dof_position_targets(q)
        self.home = q[0]

    async def _open_stage(self, path):
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.timeline import get_timeline_interface
        from pxr import UsdPhysics

        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Cannot reopen frozen USD: {error}")
        self.stage = context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(f"Invalid USD composition: {self.stage.GetCompositionErrors()}")
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        scenes = [p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(scenes) != 1 or scenes[0].GetAttribute("physxScene:timeStepsPerSecond").Get() != HZ:
            raise ValueError(f"Expected one {HZ} Hz physics scene")
        SimulationManager.switch_physics_engine("physx")
        self.world = World(physics_dt=DT, rendering_dt=1 / 24, stage_units_in_meters=1,
                           physics_prim_path=str(scenes[0].GetPath()))
        await self.world.initialize_simulation_context_async()
        SimulationManager.enable_fabric(False)
        await self.world.reset_async()
        timeline = get_timeline_interface()
        timeline.pause()
        timeline.commit()

    def _gravity(self):
        effort = self.art.get_dof_gravity_compensation_forces().numpy().copy()
        effort[:, self.arm_indices] = np.clip(effort[:, self.arm_indices], -self.arm_caps, self.arm_caps)
        for fingers in self.fingers.values():
            effort[:, fingers] = 0.
        maximum = np.maximum(self.arm_caps - abs(effort[:, self.arm_indices]), 0.)
        return effort, maximum

    def settle(self, seconds):
        from isaacsim.core.simulation_manager import SimulationManager

        for _ in range(round(seconds * HZ)):
            effort, limits = self._gravity()
            self.art.set_dof_max_efforts(limits, dof_indices=self.arm_indices)
            self.art.set_dof_efforts(effort)
            SimulationManager.step()

    def set_profile(self, profile):
        if profile == self.profile:
            return
        old = self.profiles[self.profile].get("stiffness", {})
        new = self.profiles[profile].get("stiffness", {})
        if old != new:
            stiffness, damping = (a.copy() for a in self.gains)
            for name, value in new.items():
                stiffness[0, self.names_to_indices[name]] = value
            self.art.set_dof_gains(stiffnesses=stiffness, dampings=damping, update_default_gains=False)
        self.profile = profile

    def drive(self, q, dq):
        from isaacsim.core.simulation_manager import SimulationManager

        effort, limits = self._gravity()
        maximum = np.empty_like(effort)
        maximum[:, self.arm_indices] = limits
        for side, fingers in self.fingers.items():
            maximum[:, fingers] = self.profiles[self.profile]["finger_force_n"][side]
        self.art.set_dof_max_efforts(maximum)
        self.art.set_dof_efforts(effort)
        self.art.set_dof_position_targets(q[None, :])
        self.art.set_dof_velocity_targets(dq[None, :])
        SimulationManager.step()
