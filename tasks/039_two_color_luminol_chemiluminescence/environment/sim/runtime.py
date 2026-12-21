"""Run the frozen luminol workcell with the source process model and native controls."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import launch


def forward(model, side, names, joint_positions):
    return model.fk(model.flange(side), dict(zip(names, joint_positions, strict=True)))


class Workcell:
    def __init__(self, app, scene, setup):
        import carb
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        from model.contacts import Contacts
        from model.kinematics import RobotModel
        from model.paths import LUMINOL_VIAL, PHYSICS, VESSELS
        from pxr import PhysxSchema
        from model.process import ProcessEngine, PreparationCupLoad
        from model.render import apply_render_settings
        from model.robot import PALMS, ROBOT
        from model.scoring import Checks
        from model.vfx import ReactionVisuals

        context = omni.usd.get_context()
        if not context.open_stage(str(scene)):
            raise RuntimeError(f"Could not open the frozen scene: {scene}")
        app.update()
        self.stage = context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(str(self.stage.GetCompositionErrors()))
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.cfg, self.meta = setup["source_config"], setup["metadata"]
        apply_render_settings(self.cfg)
        self.hz = setup["physics_hz"]
        self.dt = 1 / self.hz
        SimulationManager.switch_physics_engine("physx")
        self.world = World(physics_dt=self.dt, rendering_dt=1/24, stage_units_in_meters=1.,
                           set_defaults=False, physics_prim_path=PHYSICS)
        self.world.reset()
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)

        model = RobotModel(self.stage)
        self.kinematic_chains = {
            side: SimpleNamespace(forward=partial(forward, model, side, arm["joints"]))
            for side, arm in setup["arms"].items()
        }
        self.art = Articulation(ROBOT)
        labels = {path: name for name, path in setup["joints"].items()}
        self.names = [labels[str(path)] for path in self.art.dof_paths[0]]
        if len(self.art) != 1 or len(self.names) != len(labels):
            raise ValueError("Unexpected actuator layout")
        self.home = np.asarray([setup["home_positions_rad"][name] for name in self.names], dtype=np.float32)
        initial = self.home[None]
        zero = np.zeros_like(initial)
        self.art.set_dof_positions(initial)
        self.art.set_dof_velocities(zero)
        self.art.set_dof_position_targets(initial)
        self.art.set_dof_velocity_targets(zero)

        self.paths = (*VESSELS, *PALMS.values())
        self.bodies = RigidPrim(list(self.paths))
        self.contacts = Contacts(self.dt)
        self.vial_physics = PhysxSchema.PhysxRigidBodyAPI(self.stage.GetPrimAtPath(LUMINOL_VIAL))
        self.vial_contact_reinforced = False
        for _ in range(round(.45 * self.hz)):
            self.contacts.clear()
            self.world.step(render=False)
        self.poses = self.measure()
        for path in VESSELS:
            if np.linalg.norm(self.poses[path][0] - self.meta["homes"][path]) >= .004:
                raise RuntimeError(f"Initial settling displaced {path}")
        self.process = ProcessEngine(self.cfg, self.meta["homes"])
        self.prep_load = PreparationCupLoad(self.process)
        self.visuals = ReactionVisuals(self.stage, self.cfg)
        self.visuals.set_view_lighting(self.meta)
        self.checks = Checks(self.cfg, self.meta["homes"], self.hz)
        self.tick = 0
        self.visual_tick = -1
        self.state = self.process.render_state()
        self.checks.sample(self.process, self.state, self.poses, self.contacts, self.tick)

    def measure(self):
        xyz, quat = self.bodies.get_world_poses()
        rotations = Rotation.from_quat(quat.numpy(), scalar_first=True).as_matrix()
        return dict(zip(self.paths, zip(xyz.numpy(), rotations, strict=True), strict=True))

    def read(self):
        return tuple(fn().numpy()[0] for fn in (
            self.art.get_dof_positions, self.art.get_dof_velocities, self.art.get_dof_efforts))

    def advance(self, q, _velocity, tick):
        self.art.set_dof_position_targets(q[None])
        self.contacts.clear()
        self.world.step(render=False)
        if self.contacts.vial_deep_contact and not self.vial_contact_reinforced:
            # Improve the next contact solve without changing the cup pose or the robot target.
            self.vial_physics.CreateSolverPositionIterationCountAttr().Set(64)
            self.vial_physics.CreateSolverVelocityIterationCountAttr().Set(8)
            self.vial_physics.CreateEnableSpeculativeCCDAttr().Set(True)
            # Detect nearby finger contacts across the thickness of the glass wall.
            for collider in self.vial_physics.GetPrim().GetChild("Colliders").GetChildren():
                if collider.GetName().startswith("Wall_"):
                    collider.GetAttribute("physxCollision:contactOffset").Set(0.0012)
            self.vial_contact_reinforced = True
        self.tick = tick
        self.poses = self.measure()
        self.process.step(self.dt, self.poses, self.contacts)
        self.prep_load.sync(self.process)
        self.state = self.process.render_state()
        self.checks.sample(self.process, self.state, self.poses, self.contacts, tick)

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        if self.visual_tick != self.tick:
            self.visuals.sync(self.state, self.meta, {path: pose[1] for path, pose in self.poses.items()})
            self.visual_tick = self.tick

    def close(self):
        self.contacts.close()
        self.world.stop()
        self.world.clear_instance()


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, Workcell,
                  native_physx=True, create_new_stage=False)
