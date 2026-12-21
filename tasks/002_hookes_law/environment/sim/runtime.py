"""Frozen Hooke workcell with native gravity compensation and contact readback."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scoring import PhysicalChecks
from simbench.workcell.native_session import launch

SIM = Path(__file__).resolve().parent
APPARATUS = "/World/Experiment/Apparatus"
PHYSICS = "/physicsScene"
EFFORT_LIMITS = np.array([87.] * 4 + [12.] * 3)


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.physx
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.kit.async_engine import run_coroutine
        from omni.physx.bindings._physx import SETTING_COLLISION_APPROXIMATE_CYLINDERS
        from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics

        self.sim = SimulationManager
        self.dt = 1 / setup["physics_hz"]
        omni.timeline.get_timeline_interface().stop()
        World.clear_instance()
        self.sim.switch_physics_engine("physx")
        carb.settings.get_settings().set_bool(SETTING_COLLISION_APPROXIMATE_CYLINDERS, False)
        context = omni.usd.get_context()

        async def initialize():
            ok, error = await context.open_stage_async(str(path))
            if not ok:
                raise RuntimeError(error)
            stage = context.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            if [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)] != [PHYSICS]:
                raise ValueError("Unexpected frozen PhysicsScene")
            world = World(physics_dt=self.dt, rendering_dt=1/24, stage_units_in_meters=1,
                          physics_prim_path=PHYSICS, set_defaults=False)
            await world.initialize_simulation_context_async()
            self.sim.enable_fabric(False)
            await world.reset_async()
            omni.timeline.get_timeline_interface().pause()
            return stage, world

        boot = run_coroutine(initialize())
        while not boot.done():
            app.update()
        self.stage, self.world = boot.result()
        physics = self.world.get_physics_context()
        physics.set_solver_type("TGS")
        physics.enable_stabilization(True)
        physics.enable_ccd(True)
        scene = self.stage.GetPrimAtPath(PHYSICS)
        PhysxSchema.PhysxSceneAPI(scene).CreateEnableExternalForcesEveryIterationAttr().Set(True)
        if scene.GetAttribute("physxScene:timeStepsPerSecond").Get() != setup["physics_hz"]:
            raise ValueError("Frozen physics rate differs from the task configuration")
        model = setup["hooke"]
        self.art = Articulation(model["robot"]["root"])
        by_path = {p: n for n,p in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.art.dof_paths[0]]
        lookup = {name: i for i, name in enumerate(self.names)}
        self.arm_indices = [np.array([lookup[n] for n in arm["joints"]]) for arm in setup["arms"].values()]
        self.finger_indices = [np.array([lookup[n] for n in names]) for names in setup["finger_joints"].values()]
        self.home = np.zeros(len(self.names), dtype=np.float32)
        for side, arm, fingers in zip(setup["arms"],self.arm_indices,self.finger_indices,strict=True):
            self.home[arm] = model["robot"]["initial_"+side+"_joint_positions"]
            self.home[fingers] = .035
        q = self.home[None]
        zero = np.zeros_like(q)
        self.art.set_dof_positions(q)
        self.art.set_dof_velocities(zero)
        self.art.set_dof_position_targets(q)
        self.art.set_dof_velocity_targets(zero)
        self.steps = 0
        self.contacts = []

        def report(headers, contacts):
            for item in headers:
                a, b = (str(PhysicsSchemaTools.intToSdfPath(getattr(item, k))) for k in ("actor0","actor1"))
                if not any(p.startswith(("/World/Experiment/","/World/DualArm/")) for p in (a,b)):
                    continue
                impulse = np.zeros(3)
                for i in range(item.contact_data_offset,item.contact_data_offset+item.num_contact_data):
                    impulse += np.asarray(contacts[i].impulse,dtype=float)
                if np.linalg.norm(impulse) > 1e-9:
                    self.contacts.append({"actor0":a,"actor1":b,"time_s":self.steps*self.dt})

        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(report)
        for _ in range(setup["source_initialization"]["settle_steps"]):
            self.physics_tick()
        self.contacts.clear()
        tray_path = APPARATUS+"/Tray"
        loads = [f"/World/Experiment/Mass{i}" for i in range(3)]
        bodies = RigidPrim(loads+[tray_path])
        order = [str(p) for p in bodies.paths]
        self.tray = RigidPrim(tray_path)
        self.apparatus_z = model["apparatus_world_position_m"][2]

        def body_states():
            values = [a.numpy().astype(float) for a in (*bodies.get_world_poses(), *bodies.get_velocities())]
            return {path:[v[i] for v in values] for i,path in enumerate(order)}

        spring = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(APPARATUS+"/Joints/Spring"), "linear")
        data = SimpleNamespace(e=self, body_states=body_states, tray_path=tray_path, mass_paths=loads,
                              baseline_z=float(self.tray.get_world_poses()[0].numpy()[0,2]),
                              height=float(model["mass_height_m"]),
                              slot_positions=np.asarray(model["mass_start_world_m"]),
                              mass_kg=[float(RigidPrim(p).get_masses().numpy().item()) for p in loads],
                              k=float(spring.GetStiffnessAttr().Get()),
                              g=float(UsdPhysics.Scene(scene).GetGravityMagnitudeAttr().Get()),
                              rules=model["rules"])
        self.checks = PhysicalChecks(data, self.dt, .10)

    def physics_tick(self):
        efforts = self.art.get_dof_gravity_compensation_forces().numpy()
        for arm, fingers in zip(self.arm_indices,self.finger_indices,strict=True):
            efforts[0,arm] = np.clip(efforts[0,arm], -EFFORT_LIMITS, EFFORT_LIMITS)
            available = np.maximum(0., EFFORT_LIMITS-np.abs(efforts[0,arm]))
            self.art.set_dof_max_efforts(available[None],dof_indices=arm)
            efforts[0,fingers] = 0.
        self.art.set_dof_efforts(efforts)
        self.sim.step()

    def advance(self, position, velocity, tick):
        self.art.set_dof_position_targets(position[None])
        self.art.set_dof_velocity_targets(velocity[None])
        self.physics_tick()
        self.steps = tick
        self.checks.observe()

    def read(self):
        return tuple(f().numpy()[0] for f in
                     (self.art.get_dof_positions,self.art.get_dof_velocities,self.art.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        from model.spring_visual import update_spring_visual
        z = float(self.tray.get_world_poses()[0].numpy()[0,2])
        update_spring_visual(self.stage, APPARATUS, z-self.apparatus_z)

    def close(self):
        self.subscription = None
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(SIM, seed, Workcell)

