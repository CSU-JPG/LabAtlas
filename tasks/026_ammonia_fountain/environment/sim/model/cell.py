"""Physical state and process updates from the frozen LabAtlas workcell."""
import math

import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager as SM
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

from . import preparation, robot
from .checks import Checks
from .ik import DualArmIK
from .process import ProcessModel

DT = 1 / 240

BODY_NAMES = ("WaterBeaker", "StopcockHandle", *preparation.Preparation.MOVABLE)

DYNAMIC_MASS_BODIES = ("WaterBeaker",)

def array(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=float)


class Workcell:
    def __init__(self):
        self.stage = None
        self.world = None
        self.system = None
        self.kin = None
        self.meta = None
        self.steps = 0
        self.body_views = {}
        self.hands = {}
        self.body_index = {}
        self._state_group_indices = {}
        self._frame_step = -1
        self._frame_cache = None
        self._empty_mass_cache = {}
        self._content_mass_cache = {}
        self.model = None
        self.preparation = None
        self._state_view = None

    @classmethod
    async def open(cls, path, setup):
        SM.switch_physics_engine("physx")
        SM.enable_fabric(False)
        self = cls()
        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Could not open frozen fountain scene: {error}")
        self.stage = context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(self.stage.GetCompositionErrors())
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        preparation.configure_labware(self.stage)
        for key, value in setup["render"].items():
            carb.settings.get_settings().set(key, value)
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
        self.meta = setup["metadata"]
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=DT,
                           physics_prim_path=setup["physics_scene"])
        self.world.get_physics_context().set_solver_type("TGS")
        self._finger_contacts()
        self.kin = DualArmIK(self.stage, self.meta["robot"])
        self.system, self.meta["robot"]["indices"] = robot.create_view(self.meta["robot"])

        objects = self.meta["objects"]
        paths = {name: objects[name]["root"] for name in BODY_NAMES}
        bulbs = {"InitiatorBulbLeft": "bulb_left", "InitiatorBulbRight": "bulb_right"}
        paths.update({name: objects["InitiatorBulb"][key] for name, key in bulbs.items()})
        for name, prim in paths.items():
            self.body_views[name] = RigidPrim(prim, name=name)
        for side, arm in self.meta["robot"]["arms"].items():
            self.hands[side] = RigidPrim(arm["hand"], name=f"hand_{side}")
        self.body_index = {name: index for index, name in enumerate(paths)}
        fingers_and_hands = [self.meta["robot"]["arms"][side]["hand"] for side in self.hands]
        self._state_view = RigidPrim([*paths.values(), *fingers_and_hands], name="AmmoniaFountainStateBodies")
        self._state_group_indices = {
            "objects": {name: self.body_index[name] for name in BODY_NAMES},
            "hands": {side: len(paths) + index for index, side in enumerate(self.hands)},
            "bulbs": {name: self.body_index[name] for name in bulbs},
        }

        await self.world.reset_async()
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.pause()
        await omni.kit.app.get_app().next_update_async()
        for name in DYNAMIC_MASS_BODIES:
            if "empty_mass_properties" not in objects[name]:
                body = self.body_views[name]
                objects[name]["empty_mass_properties"] = {
                    "mass_kg": float(array(body.get_masses()).ravel()[0]),
                    "center_of_mass_m": array(body.get_coms()[0]).ravel()[:3].tolist(),
                    "inertia_tensor_kg_m2": array(body.get_inertias()).ravel()[:9].tolist(),
                }
            self._empty_mass_cache[name] = objects[name]["empty_mass_properties"]
        q = self._initial_q()
        self.system.set_dof_positions(q)
        self.system.set_dof_position_targets(q)
        self.system.set_dof_velocities(np.zeros_like(q))
        for _ in range(24):
            self.system.set_dof_position_targets(q)
            self.step()
        self.steps = 0
        self._frame_step = -1
        self._frame_cache = None
        self.preparation = preparation.Preparation(self)
        self.model = ProcessModel(self)
        self.sync_render_state()
        names = {path: name for name, path in setup["joints"].items()}
        self.names = [names[str(path)] for path in self.system.dof_paths[0]]
        self.home = self.read()[0].copy()
        self.feed_forward_active = False
        self.visual_tick = self.steps
        self.checks = Checks(self)
        self.checks.sample()
        self.timeline.commit()
        return self

    def read(self):
        return tuple(array(fn())[0] for fn in (
            self.system.get_dof_positions, self.system.get_dof_velocities, self.system.get_dof_efforts))

    def read_hands(self):
        world = self._group_states("hands")
        poses = {side: {key: hand[key] for key in ("position_m", "quaternion_wxyz")} for side, hand in world.items()}
        q = self.read()[0]
        openings = {side: float(q[indices["fingers"]].sum())
                    for side, indices in self.meta["robot"]["indices"].items()}
        return poses, openings

    def advance(self, q, dq, tick):
        self.system.set_dof_position_targets(q[None])
        active = bool(np.any(dq))
        if active or self.feed_forward_active:
            self.system.set_dof_velocity_targets(dq[None])
        self.feed_forward_active = active
        self.step()
        self.checks.sample()
        if self.preparation.contacts.errors:
            raise RuntimeError("Could not sample native finger contacts")

    def update_usd(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        if self.visual_tick != self.steps:
            self.preparation.sync_visuals()
            self.model.sync_visuals()
            self.visual_tick = self.steps

    def close(self):
        self.preparation.close()
        self.timeline.stop()
        self.timeline.commit_silently()
        World.clear_instance()

    def _initial_q(self):
        q = np.zeros((1, int(self.system.num_dofs)), dtype=float)
        idx = self.meta["robot"]["indices"]
        for side in ("left", "right"):
            q[0, idx[side]["arm"]] = np.asarray(self.meta["robot"]["initial_q_by_side"][side], dtype=float)
            q[0, idx[side]["fingers"]] = [0.038, 0.038]
        return q

    def _finger_contacts(self):
        mat = UsdShade.Material.Define(self.stage, "/World/DualArm/Looks/FingerContact")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr().Set(0.95)
        api.CreateDynamicFrictionAttr().Set(0.80)
        api.CreateRestitutionAttr().Set(0.0)
        for side in ("left", "right"):
            arm = self.meta["robot"]["arms"][side]
            for link in Usd.PrimRange(self.stage.GetPrimAtPath(arm["root"])):
                if link.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr().Set(0.0)
            for f in ("left_finger", "right_finger"):
                link = self.stage.GetPrimAtPath(arm[f])
                for prim in Usd.PrimRange(link):
                    if not prim.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    UsdShade.MaterialBindingAPI.Apply(prim).GetDirectBindingRel("physics").SetTargets([mat.GetPath()])
                    pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    pc.CreateContactOffsetAttr().Set(0.00015)
                    pc.CreateRestOffsetAttr().Set(0.0)
                    pc.CreateTorsionalPatchRadiusAttr().Set(0.004)
                    pc.CreateMinTorsionalPatchRadiusAttr().Set(0.002)

    def _read_body_arrays(self):
        p, q = self._state_view.get_world_poses()
        v = self._state_view.get_linear_velocities()
        w = self._state_view.get_angular_velocities()
        return (
            array(p).reshape(-1, 3),
            array(q).reshape(-1, 4),
            array(v).reshape(-1, 3),
            array(w).reshape(-1, 3),
        )

    def _frame_body_arrays(self):
        if self._frame_step != self.steps or self._frame_cache is None:
            self._frame_cache = self._read_body_arrays()
            self._frame_step = self.steps
        return self._frame_cache

    def _group_states(self, group, frame=None):
        p, q, v, w = self._frame_body_arrays() if frame is None else frame
        return {
            name: {
                "position_m": p[idx].tolist(),
                "quaternion_wxyz": q[idx].tolist(),
                "linear_velocity_mps": v[idx].tolist(),
                "angular_velocity_radps": w[idx].tolist(),
            }
            for name, idx in self._state_group_indices[group].items()
        }

    def update_contents_mass(self, name, added_mass_kg, radius_m, bottom_z_m):
        added = max(0.0, float(added_mass_kg))
        key = round(added, 6)
        if self._content_mass_cache.get(name) == key:
            return
        props = self._empty_mass_cache[name]
        base = float(props["mass_kg"])
        old = np.asarray(props["center_of_mass_m"], dtype=float)
        inertia = np.asarray(props["inertia_tensor_kg_m2"], dtype=float).copy().reshape(3, 3)
        height = max(0.001, added / (1000.0 * math.pi * radius_m ** 2))
        center = np.array([0.0, 0.0, float(bottom_z_m) + 0.5 * height], dtype=float)
        total = base + added
        com = (base * old + added * center) / total
        for m, pos in ((base, old), (added, center)):
            d = pos - com
            inertia += m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        inertia += np.diag([added * (3 * radius_m ** 2 + height ** 2) / 12.0] * 2 + [added * radius_m ** 2 / 2.0])
        bv = self.body_views[name]
        bv.set_masses([[total]])
        bv.set_coms(com[None, :], [[1.0, 0.0, 0.0, 0.0]])
        bv.set_inertias(inertia.reshape(1, 9))
        self._content_mass_cache[name] = key

    def step(self, n=1):
        for _ in range(int(n)):
            robot.gravity_compensate(self.system, self.meta["robot"])
            SM.step()
            self.steps += 1
            if self.preparation is not None:
                self.preparation.update(DT, self._frame_body_arrays())
            if self.model is not None:
                self.model.update(DT)

    def sync_render_state(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        if self.preparation is not None:
            self.preparation.sync_visuals()
        if self.model is not None:
            self.model.sync_visuals()
