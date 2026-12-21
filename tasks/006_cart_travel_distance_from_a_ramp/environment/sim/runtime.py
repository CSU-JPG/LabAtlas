"""Bind the frozen ramp and cart to native dynamics and task scoring."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import NativeSession, launch, pose


class Workcell:
    gripper_effort_limits_n = {"left": [-30., 30.], "right": [-30., 30.]}

    @classmethod
    async def from_scene(cls, path, setup):
        import carb
        import omni.kit.app
        import omni.timeline
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from omni.physx.bindings._physx import SETTING_COLLISION_APPROXIMATE_CYLINDERS
        from pxr import UsdPhysics
        from model import robot
        from model.validate import Validator

        self = cls()
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.stop()
        World.clear_instance()
        SM.switch_physics_engine("physx")
        carb.settings.get_settings().set_bool(SETTING_COLLISION_APPROXIMATE_CYLINDERS, False)
        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Unable to open frozen ramp scene: {error}")
        self.world = World(physics_dt=1 / setup["physics_hz"], rendering_dt=1 / 24,
                           stage_units_in_meters=1, physics_prim_path="/World/PhysicsScene",
                           set_defaults=False)
        await self.world.initialize_simulation_context_async()
        self.stage = context.get_stage()
        self.meta = setup["metadata"]
        self.world.get_physics_context().set_solver_type("TGS")
        SM.enable_fabric(False)
        await self.world.reset_async()
        self.timeline.pause()
        await omni.kit.app.get_app().next_update_async()
        self.system = robot.create_view(self.meta["robot"])
        self.cart_system = Articulation(self.meta["cart"]["body"])
        self.cart_body = RigidPrim(self.meta["cart"]["body"])
        self.wheels = RigidPrim(self.meta["cart"]["wheels"])
        self.ramp_views = {n: RigidPrim(p) for n, p in self.meta["ramp"]["bodies"].items()}
        self.hands = {s: RigidPrim(a["hand"]) for s, a in self.meta["robot"]["arms"].items()}
        self.lula = {s: robot.Kinematics(self.stage, self.meta["robot"], s) for s in self.hands}
        paths = list(self.cart_system.dof_paths[0])
        if set(paths) != set(self.meta["cart"]["joint_paths"]):
            raise RuntimeError("Frozen cart joint mapping changed")
        self.bodies = RigidPrim([*self.meta["ramp"]["bodies"].values(), *self.cart_body.paths, *self.wheels.paths])
        q = robot.home_targets(self.meta["robot"])
        dq = np.zeros_like(q)
        self.system.set_dof_positions(q)
        self.system.set_dof_velocities(dq)
        self.system.set_dof_position_targets(q)
        self.system.set_dof_velocity_targets(dq)
        state = setup["initial_state"]

        def restore(view):
            order = [state["body_paths"].index(p) for p in view.paths]
            body = state["bodies"]
            view.set_world_poses(np.asarray(body["position_m"], dtype=np.float32)[order],
                                 np.asarray(body["quaternion_wxyz"], dtype=np.float32)[order])
            view.set_velocities(linear_velocities=np.asarray(body["linear_velocity_mps"], dtype=np.float32)[order],
                                angular_velocities=np.asarray(body["angular_velocity_radps"], dtype=np.float32)[order])

        restore(self.cart_body)
        for view in self.ramp_views.values():
            api = UsdPhysics.RigidBodyAPI(self.stage.GetPrimAtPath(view.paths[0]))
            if not api.GetKinematicEnabledAttr().Get():
                restore(view)
        order = [state["cart_dof_paths"].index(p) for p in paths]
        self.cart_system.set_dof_positions(np.asarray(state["cart_q_rad"], dtype=np.float32)[:, order])
        self.cart_system.set_dof_velocities(np.asarray(state["cart_qdot_radps"], dtype=np.float32)[:, order])
        self.gripper_efforts_N = dict.fromkeys(self.hands, 0.)
        self.gripper_effort_budgets = {}
        for _ in range(3 * setup["physics_hz"]):
            robot.gravity_compensate(self.system, self.meta["robot"], self.gripper_efforts_N)
            SM.step()
        self.steps = 0
        self.update_usd()
        self.home = self.system.get_dof_positions().numpy()[0].copy()
        names = {p: name for name, p in setup["joints"].items()}
        self.names = [names[str(p)] for p in self.system.dof_paths[0]]
        self.kinematic_chains = self.lula
        self.judge = Validator(self)
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.timeline.pause()
        self.timeline.commit()
        self.judge.sample()
        self.checks = Evaluation(self.judge)
        return self

    def set_gripper_effort(self, side, value):
        active, follower = self.meta["robot"]["indices"][side]["fingers"]
        self.system.set_dof_max_efforts(np.array([[30. - abs(value), 0.]], dtype=np.float32),
                                        dof_indices=[active, follower])
        self.gripper_efforts_N[side] = value

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.system.get_dof_positions, self.system.get_dof_velocities,
                                               self.system.get_dof_efforts))

    def read_hands(self):
        from model.robot import TCP_OFFSET

        q = self.system.get_dof_positions().numpy()[0]
        poses, openings = {}, {}
        for side, view in self.hands.items():
            p, wxyz = (v.numpy()[0] for v in view.get_world_poses())
            p = p + Rotation.from_quat(wxyz, scalar_first=True).apply(TCP_OFFSET)
            poses[side] = {"position_m": p.tolist(), "quaternion_wxyz": wxyz.tolist()}
            openings[side] = float(q[self.meta["robot"]["indices"][side]["fingers"]].sum())
        return poses, openings

    def advance(self, q, dq, tick):
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from model.robot import gravity_compensate

        self.system.set_dof_position_targets(q[None])
        self.system.set_dof_velocity_targets(dq[None])
        gravity_compensate(self.system, self.meta["robot"], self.gripper_efforts_N)
        SM.step()
        self.steps = tick
        self.judge.sample()
        if self.judge.failures or self.judge.contact_errors:
            raise RuntimeError(f"Ramp evidence unavailable: {self.judge.failures or self.judge.contact_errors}")

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        pass

    def close(self):
        from isaacsim.core.api import World

        self.judge.close()
        self.timeline.stop()
        self.timeline.commit_silently()
        World.clear_instance()


class Evaluation:
    def __init__(self, judge):
        self.judge = judge

    def result(self):
        judge = self.judge
        checks = {}
        def add(name, passed, evidence):
            checks[name] = {"passed": bool(passed),
                            "evidence": {"status": "passed" if passed else "failed", **evidence}}

        for group, (height, trial) in enumerate(zip(judge.heights, judge.trials, strict=True)):
            cm = round(height * 100)
            if group:
                add(f"lock_at_{cm}cm", judge.group_locked[group],
                    {"unlock_observed": judge.group_unlocked[group], "locked_at_s": judge.group_lock_time[group],
                     "minimum_pin_q_m": judge.minimum_pin_q_m,
                     "maximum_release_height_m": judge.maximum_release_height_m})
            start = trial["placement"]
            add(f"place_and_wait_at_{cm}cm", start is not None,
                {"target_height_m": height, "wait_started_at_s": trial["wait_start_s"], **(start or {})})
            release_ok = trial["cart_released_at_s"] is not None
            evidence = {
                "release_at_s": trial["release_s"], "cart_released_at_s": trial["cart_released_at_s"],
                "lift_completed_at_s": trial["lift_done_s"],
                "maximum_gate_sideways_travel_m": trial["stroke_max_xy_m"],
                "push_contact_count": trial["push_contact_count"], "stopped_at_s": trial["stop_s"],
                "support_held_during_roll": trial["support_held_during_roll"],
                "distance_m": trial["distance_m"], "settled_corner_range_m": trial["stop_body_range_m"],
            }
            if group == len(judge.heights) - 1:
                evidence.update(final_track=judge.final_track,
                                distances_m=[t["distance_m"] for t in judge.trials])
            add(f"release_and_measure_at_{cm}cm", release_ok, evidence)
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}


def build(app, path, setup):
    from omni.kit.async_engine import run_coroutine

    pending = run_coroutine(Workcell.from_scene(path, setup))
    while not pending.done():
        app.update()
    return pending.result()


class RampSession(NativeSession):
    def kinematics(self, request):
        from model.robot import TCP_OFFSET

        side = request["side"]
        solver = self.workcell.lula[side]
        if request["op"] == "fk":
            p, r = solver.forward(request["q"])
            matrix = np.eye(4)
            matrix[:3, :3] = r
            matrix[:3, 3] = np.asarray(p).ravel() + r @ TCP_OFFSET
            return {"pose": pose(matrix)}
        target = request["pose"]
        orientation = target["quaternion_wxyz"]
        rotation = Rotation.from_quat(orientation, scalar_first=True)
        position = np.asarray(target["position_m"]) - rotation.apply(TCP_OFFSET)
        seed = request.get("seed")
        if seed is None:
            ids = self.workcell.meta["robot"]["indices"][side]["arm"]
            seed = self.workcell.system.get_dof_positions().numpy()[0, ids]
        q, ok = solver.solve(position, orientation, seed)
        return {"ok": True, "q": q.tolist()} if ok else {"ok": False}


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True,
                  session_type=RampSession, create_new_stage=False)

