"""Native optical workcell with fixed-bench spectroscopy and live filter state."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import NativeSession, launch, pose


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.types import ArticulationAction
        from model.arx_x5_ik import ArxX5Kinematics, JOINT_NAMES
        from model.optics_process import OpticalSpectrumProcess
        from model.verifier import IndependentVerifier

        cfg = setup["configuration"]
        self.dt = 1 / setup["physics_hz"]
        context = omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError("Cannot open the frozen projection bench")
        for _ in range(8):
            app.update()
        self.stage = context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.world = World(physics_dt=self.dt, rendering_dt=1/60, stage_units_in_meters=1.)
        self.robot = SingleArticulation(prim_path=setup["articulation"], name="arx_x5")
        self.world.scene.add(self.robot)
        self.world.reset()
        self.names = list(self.robot.dof_names)
        self.kin = ArxX5Kinematics(cfg["robot"]["base_world_m"], float(cfg["robot"]["base_yaw_deg"]))
        self.kinematic_chains = {"right": self.kin}
        self.arm = [self.names.index(n) for n in JOINT_NAMES]
        self.fingers = [self.names.index(n) for n in setup["finger_joints"]["right"]]
        q = np.zeros(len(self.names), dtype=np.float32)
        q[self.arm] = np.radians(cfg["robot"]["ready_joint_deg"])
        q[self.fingers] = cfg["robot"]["initial_gripper_m"]
        self.robot.set_joint_positions(q)
        self.robot.apply_action(ArticulationAction(joint_positions=q))
        for _ in range(24):
            self.world.step(render=False)
        states = path.parent / "spectrum"
        textures = [(states/f"screen_albedo_c{i:02d}.png", states/f"screen_emission_c{i:02d}.png")
                    for i in range(11)]
        self.optics = OpticalSpectrumProcess(self.stage, cfg, textures)
        self.optics.update()
        self.home = q
        self.checks = IndependentVerifier(cfg)
        for k, v in setup["render"].items():
            carb.settings.get_settings().set(k, v)

    def read(self):
        return tuple(np.asarray(fn(), dtype=float).ravel() for fn in (
            self.robot.get_joint_positions, self.robot.get_joint_velocities, self.robot.get_measured_joint_efforts))

    def read_hands(self):
        q = np.asarray(self.robot.get_joint_positions(), dtype=float)
        p, r = self.kin.fk_tcp(q[self.arm])
        return {"right": {"position_m": p.tolist(), "quaternion_wxyz": Rotation.from_matrix(r).as_quat(
            scalar_first=True).tolist()}}, {"right": float(q[self.fingers[0]]) * 2.0}

    def advance(self, q, dq, tick):
        from isaacsim.core.utils.types import ArticulationAction

        self.robot.apply_action(ArticulationAction(joint_positions=q))
        self.world.step(render=False)
        hands, grip = self.read_hands()
        tc = np.asarray(hands["right"]["position_m"])
        self.checks.update(tick * self.dt, self.optics.update(), tc, grip["right"])

    def update_usd(self):
        pass

    def refresh_visuals(self):
        pass

    def close(self):
        from isaacsim.core.api import World

        self.world.stop()
        World.clear_instance()


class OpticsSession(NativeSession):
    def kinematics(self, request):
        cell = self.workcell
        if request["op"] == "fk":
            p, rotation = cell.kin.fk_tcp(request["q"])
            xf = np.eye(4)
            xf[:3,:3], xf[:3,3] = rotation, p
            return {"pose": pose(xf)}
        goal = request["pose"]
        seed = request.get("seed", cell.read()[0][cell.arm])
        r = Rotation.from_quat(goal["quaternion_wxyz"], scalar_first=True).as_matrix()
        q, position_error, angle_error = cell.kin.solve_ik(goal["position_m"], r, seed)
        if q is None or position_error > .002 or angle_error > .02:
            return {"ok": False}
        return {"ok": True, "q": q.tolist()}


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, Workcell, warm_before_physics=True,
                  session_type=OpticsSession, create_new_stage=False)
