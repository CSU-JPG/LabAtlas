"""Harbor workcell with native M6 drives and measured liquid-tool interactions."""

from pathlib import Path

import numpy as np

from model.process import Solution
from scoring import Checks
from simbench.workcell.native_session import HZ, launch

SIM = Path(__file__).resolve().parent
TOOL_CONTROLS = {
    "aspirate_makeup": [0.001, 1.0],
    "dispense_flask": [0.001, 1.0],
    "prepare_mix": [0.0, 0.0],
    "cancel": [0.0, 0.0],
}


class Workcell:
    tool_controls = TOOL_CONTROLS

    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import RigidPrim
        from omni.kit.async_engine import run_coroutine
        from model.mechanics import Runtime
        from model.visuals import Visuals

        self.native = Runtime()
        ready = run_coroutine(self.native.initialize(path, setup["metadata"], setup["physics"]))
        while not ready.done():
            app.update()
        ready.result()
        r = self.native
        if r.hz != HZ:
            raise ValueError("Frozen control clock differs from the Harbor clock")
        if len(r.names) != 27 or set(r.names) != set(setup["joints"]):
            raise ValueError("Unexpected native M6/Wuji drive layout")
        r.set_initial_arm(setup["initial_arm_rad"])
        r.settle(setup["initial_settle_ticks"] / HZ)
        r.readout_order = {key: index for index, key in enumerate(r.bodies)}
        r.readout = RigidPrim([r.meta["objects"][name]["path"] for name in r.bodies])
        r.read_poses()
        self.stage = r.stage
        self.names = r.names
        self.home = r.target.copy()
        self.kinematic_chains = {"right": r.kin}
        self.solution = Solution(r)
        self.visuals = Visuals(r, self.solution)
        self.checks = Checks(r, self.solution)
        self.setup_iterations = r.config["layout"].get("flask_solver_iterations_after_sealing")
        self.mix_requested = False

    def set_tool_control(self, command):
        model = self.solution
        op, amount = command["operation"], command["volume_ml"]
        if op == "aspirate_makeup":
            aspirated = min(1.0, model.water["dropper"] + amount)
            model.intent = ("drop", "aspirate", aspirated, "makeup")
        elif op == "dispense_flask":
            model.intent = ("drop", "dispense", model.water["flask"] + amount)
        elif op == "prepare_mix":
            self.mix_requested = True
        else:
            model.intent = None
            self.mix_requested = False

    def advance(self, position, _velocity, tick):
        r = self.native
        if self.mix_requested and self.setup_iterations is not None:
            _, orientation = r.pose("flask")
            if (self.solution.seated() and orientation.apply([0, 0, 1])[2] > .995
                    and not r.contact_fingers("stopper", .12) and not r.contact_fingers("flask", .12)
                    and any(r.resting_on("flask", path) for path in r.meta["flask_mixing_support_paths"])):
                print(f"025 prepared the supported capped flask for mixing at tick {tick - 1}", flush=True)
                r.set_finishing_contact_iterations(self.setup_iterations)
                self.setup_iterations = None
                self.mix_requested = False
        r.target = position
        r.step()
        r.read_poses()
        self.solution.tick()
        self.checks.observe(tick)

    def read(self):
        robot = self.native.robot
        return tuple(getter().numpy()[0] for getter in (
            robot.get_dof_positions, robot.get_dof_velocities, robot.get_dof_efforts))

    def refresh_visuals(self):
        self.visuals.update()

    def update_usd(self):
        """Fabric is disabled and the live USD transforms are already synchronized."""

    def close(self):
        self.native.subscription = None
        self.native.world.stop()
        self.native.world.clear_instance()


def create_session(seed):
    return launch(SIM, seed, Workcell)
