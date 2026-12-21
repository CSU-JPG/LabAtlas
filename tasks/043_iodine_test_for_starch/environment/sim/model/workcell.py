"""Original PhysX drive, actuator readout and live liquid model."""

from functools import partial
from types import SimpleNamespace

import numpy as np

from model import robot
from model.state import DT, SAMPLERS, SAMPLER_ANGULAR_SPEED, SAMPLER_LINEAR_SPEED, State, array
from scoring import Checks


class Workcell(State):
    def __init__(self, app, path, setup):
        from omni.kit.async_engine import run_coroutine

        self.meta = setup["metadata"]
        self.steps = 0
        self.model = None
        self.material_mass_cache = {}
        self._clear_state_cache()
        ready = run_coroutine(self.initialize(path))
        while not ready.done():
            app.update()
        ready.result()
        by_path = {p:n for n,p in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.system.dof_paths[0]]
        self.home = self.system.get_dof_positions().numpy()[0].copy()
        self.kinematic_chains = {
            side: SimpleNamespace(forward=partial(self.forward,side)) for side in self.meta["robot"]["arms"]
        }
        self.checks = Checks(self)

    async def initialize(self, path):
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from pxr import PhysxSchema, Sdf, UsdGeom, UsdPhysics
        from model.ik import DualArmIK
        from model.process_model import ProcessModel

        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        World.clear_instance()
        SM.switch_physics_engine("physx")
        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(error)
        self.stage = context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        # Give the sampler stand's contact surface enough compliance to absorb a sideload.
        stand = self.meta["objects"]["starch_sampler"]["stand_root"]
        material = self.stage.GetPrimAtPath(stand + "/ContactMaterial")
        contact = PhysxSchema.PhysxMaterialAPI.Apply(material)
        contact.CreateCompliantContactStiffnessAttr(65_000.0)
        contact.CreateCompliantContactDampingAttr(35.0)
        for name in SAMPLERS:
            for key in ("root", "actuator_root"):
                body = self.stage.GetPrimAtPath(self.meta["objects"][name][key])
                api = PhysxSchema.PhysxRigidBodyAPI(body)
                api.CreateMaxDepenetrationVelocityAttr().Set(1.0)
                api.CreateMaxLinearVelocityAttr().Set(SAMPLER_LINEAR_SPEED)
                api.CreateMaxAngularVelocityAttr().Set(float(np.rad2deg(SAMPLER_ANGULAR_SPEED)))
        self.world = World(physics_dt=DT,rendering_dt=1/24,stage_units_in_meters=1,
                           physics_prim_path="/World/PhysicsScene",set_defaults=False)
        await self.world.initialize_simulation_context_async()
        for name in ("starch_cup","water_cup"):
            path = f"/World/Experiment/{name}/Visuals/SM_Beaker_Glass/BeakerClosedShell"
            shell = self.stage.GetPrimAtPath(path)
            if shell and shell.IsA(UsdGeom.Mesh):
                UsdGeom.PrimvarsAPI(shell).CreatePrimvar("enableFastRefractionShadow",
                    Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(True)
        active = [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if active != ["/World/PhysicsScene"]:
            raise ValueError(f"Unexpected physics scene: {active}")
        self.world.get_physics_context().set_solver_type("TGS")
        SM.enable_fabric(False)
        arm = self.meta["robot"]
        self.kin = DualArmIK(self.stage,arm)
        await self.world.reset_async()
        timeline.pause()
        await omni.kit.app.get_app().next_update_async()
        self.system = robot.create_view(arm)
        self.body_views = {name:RigidPrim(info["root"]) for name,info in self.meta["objects"].items()}
        # Preserve the source view construction order before the settling ticks.
        self.actuators = {name:RigidPrim(info["actuator_root"]) for name,info in self.meta["objects"].items()
                          if "actuator_root" in info}
        self.hands = {side:RigidPrim(info["hand"]) for side,info in arm["arms"].items()}
        self.fingers = {side:[RigidPrim(info[key]) for key in ("left_finger","right_finger")]
                        for side,info in arm["arms"].items()}
        self._setup_state_reader()
        self.sampler_assemblies = {
            name: Articulation(self.meta["objects"][name]["root"].rsplit("/", 1)[0])
            for name in SAMPLERS
        }
        self.sampler_clip_counts = dict.fromkeys(SAMPLERS, 0)
        target = robot.home_targets(arm)
        for side, ids in arm["indices"].items():
            target[0,ids["arm"]] = arm["initial_q_by_side"][side]
        zero = np.zeros_like(target)
        self.system.set_dof_positions(target)
        self.system.set_dof_velocities(zero)
        self.system.set_dof_position_targets(target)
        self.system.set_dof_velocity_targets(zero)
        self.step(480)
        self.sync_render_state()
        tracking = float(np.max(np.abs(array(self.system.get_dof_positions()) - target)))
        objects = self.object_states()
        displacement = max(np.linalg.norm(np.asarray(v["position_m"])-self.meta["objects"][n]["home_position_m"])
                           for n,v in objects.items())
        speed = max(np.linalg.norm(v["linear_velocity_mps"]) for v in objects.values())
        if tracking > .02 or displacement > .002 or speed > .015:
            raise RuntimeError(f"Frozen scene did not settle: {tracking=}, {displacement=}, {speed=}")
        self.steps = 0
        self._clear_state_cache()
        self.model = ProcessModel(self)
        self.sync_render_state()
        timeline.commit()

    def forward(self, side, q):
        position, rotation = self.kin.forward(side,q)
        matrix = np.eye(4)
        matrix[:3,:3] = rotation
        matrix[:3,3] = position
        return matrix

    def advance(self, q, dq, tick):
        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        self.step()
        self.checks.observe(tick)

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions,self.system.get_dof_velocities,
                                                 self.system.get_dof_efforts))

    def read_hands(self):
        hands = self._group_states("hands")
        poses = {side:{key: values[key] for key in ("position_m","quaternion_wxyz")}
                 for side,values in hands.items()}
        q = self.system.get_dof_positions().numpy()[0]
        openings = {side:float(q[ids["fingers"]].sum())
                    for side,ids in self.meta["robot"]["indices"].items()}
        return poses, openings

    def update_usd(self):
        self.sync_render_state()

    def refresh_visuals(self):
        pass

    def close(self):
        self.checks.subscription = None
        self.world.stop()
        self.world.clear_instance()

