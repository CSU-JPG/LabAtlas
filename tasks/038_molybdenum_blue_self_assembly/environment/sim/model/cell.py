import math

import carb
import numpy as np
import omni.physx
import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager as SM
from pxr import PhysxSchema, UsdPhysics, UsdShade

from . import robot
from .ik import DualArmIK
from .process import ProcessModel
from .robot import create_view
from .validate import Evidence


DT = 1 / 240

BODY_NAMES = ("ReactionTube", "ZincCup", "MolybdateBeaker", "StirringRod", "HClDropperBottle")

def array(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=float)


class Workcell:
    def __init__(self):
        self.stage = None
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
        self._state_view = None

    @classmethod
    async def open(cls, path, setup):
        SM.switch_physics_engine("physx")
        SM.enable_fabric(False)
        self = cls()
        ctx = omni.usd.get_context()
        ok, error = await ctx.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Could not open frozen 042 scene: {error}")
        self.stage = ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.meta = setup["metadata"]
        self.world = World(stage_units_in_meters=1., physics_dt=DT, rendering_dt=DT)
        self.world.get_physics_context().set_solver_type("TGS")
        self._finger_contacts()
        self.kin = DualArmIK(self.stage, self.meta["robot"])
        self.system, self.meta["robot"]["indices"] = create_view(self.meta["robot"])

        paths = []
        for name in BODY_NAMES:
            paths.append(self.meta["objects"][name]["root"])
            self.body_index[name] = len(paths) - 1
            self.body_views[name] = RigidPrim(paths[-1], name=name)
        dropper = self.meta["objects"]["HClDropperBottle"]
        for name, key in (("BulbLeft", "bulb_left"), ("BulbRight", "bulb_right")):
            paths.append(dropper[key])
            self.body_index[name] = len(paths) - 1
            self.body_views[name] = RigidPrim(paths[-1], name=name)
        for side in ("left", "right"):
            paths.append(self.meta["robot"]["arms"][side]["hand"])
            self.body_index[f"hand_{side}"] = len(paths) - 1
            self.hands[side] = RigidPrim(paths[-1], name=f"hand_{side}")
        self._state_view = RigidPrim(paths, name="Mo154StateBodies")
        self._state_group_indices = {
            "objects": {n: self.body_index[n] for n in BODY_NAMES},
            "hands": {s: self.body_index[f"hand_{s}"] for s in self.hands},
            "bulbs": {n: self.body_index[n] for n in ("BulbLeft", "BulbRight")},
        }

        await self.world.reset_async()
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.pause()
        await omni.kit.app.get_app().next_update_async()
        q = self._initial_q()
        self.system.set_dof_positions(q)
        self.system.set_dof_position_targets(q)
        self.system.set_dof_velocities(np.zeros_like(q))
        self._empty_mass_cache = {n: self.meta["objects"][n]["empty_mass_properties"] for n in BODY_NAMES}
        for _ in range(480):
            self.system.set_dof_position_targets(q)
            self.step()
        self.steps = 0
        self._frame_step = -1
        self._frame_cache = None
        self.model = ProcessModel(self)
        self.sync_render_state()
        mapping = {p: n for n, p in setup["joints"].items()}
        self.names = [mapping[str(p)] for p in self.system.dof_paths[0]]
        self.home = self.read()[0].copy()
        self.checks = Evidence(self)
        self.checks.sample()
        self.timeline.commit()
        for key, value in setup["render"].items():
            carb.settings.get_settings().set(key, value)
        return self

    def read(self):
        return tuple(array(fn())[0] for fn in (self.system.get_dof_positions, self.system.get_dof_velocities,
                                                  self.system.get_dof_efforts))

    def read_hands(self):
        fk = self._group_states("hands")
        poses = {s: {key: fk[s][key] for key in ("position_m", "quaternion_wxyz")} for s in self.hands}
        q = self.read()[0]
        openings = {s: float(q[self.meta["robot"]["indices"][s]["fingers"]].sum()) for s in self.hands}
        return poses, openings

    def advance(self, q, dq, tick):
        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        self.step()
        self.checks.sample()
        if self.checks.contacts.errors:
            raise RuntimeError("Could not sample native finger contacts")

    def update_usd(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        self.model.sync_visuals()

    def close(self):
        self.checks.contacts.close()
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
        for p in self.stage.Traverse():
            if p.HasAPI(UsdPhysics.CollisionAPI) and any(n in str(p.GetPath()) for n in ("panda_leftfinger", "panda_rightfinger")):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
                pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
                pc.CreateContactOffsetAttr().Set(0.0001)
                pc.CreateRestOffsetAttr().Set(0.0)
                pc.CreateTorsionalPatchRadiusAttr().Set(0.003)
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
            if self.model is not None:
                self.model.update(DT)

    def read_state(self):
        frame = self._frame_body_arrays()
        res = {
            "objects": self._group_states("objects", frame),
            "hands": self._group_states("hands", frame),
            "bulbs": self._group_states("bulbs", frame),
            "time_s": self.steps * DT,
            "physics_steps": self.steps,
        }
        if self.model is not None:
            res["process"] = self.model.state()
        return res

    def sync_render_state(self):
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        if self.model is not None:
            self.model.sync_visuals()
