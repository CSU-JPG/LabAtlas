"""Reopen the frozen communicating vessels and advance the measured water circuit."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import launch

SIM = Path(__file__).resolve().parent


def arm_forward(model, side, names, q):
    return model.fk(model.flange(side), dict(zip(names, q, strict=True)))


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        from scoring import Checks
        import omni.usd
        from model.hydraulic_runtime import Runtime
        from model.plan import cup_grasp, cup_transform, open_hand, optimal_start
        from model.visuals import LiquidVisuals

        context = omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"Cannot reopen {path}")
        app.update()
        self.stage = context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        carb.settings.get_settings().set_bool("/log/async", True)
        r = self.runtime = Runtime(self.stage, setup["source_config"])
        joints = {}
        for side, foot in (("left",r.receiver_start),("right",r.source_start)):
            grasp = cup_grasp(r.model, side)
            goal = cup_transform(grasp,foot,np.eye(3))
            goal[:3,3] += [0,-.065,.054]
            q, error, angle = optimal_start(r.model,side,goal)
            if error > .003 or angle > .045:
                raise ValueError(f"Invalid frozen home pose for {side}")
            joints.update(zip((j.name for j in r.model.arm(side)),q,strict=True))
            joints.update(open_hand(grasp))
        r.initial_joints(joints)
        r.hold(.65,process=False)
        r.tick = 0
        r.contacts.last.clear()
        r.contacts.recent.clear()
        self.names, self.home = list(r.names), r.command.copy()
        if set(self.names)!=set(setup["joints"]):
            raise ValueError("Unexpected actuator mapping")
        self.kinematic_chains = {side:SimpleNamespace(forward=partial(arm_forward,r.model,side,arm["joints"]))
                                 for side,arm in setup["arms"].items()}
        self.visuals = LiquidVisuals(self.stage,r.water,r.frame)
        self.checks = Checks(r)

    def advance(self, q, dq, tick):
        r = self.runtime
        if not np.array_equal(r.command,q):
            r.robot.set_dof_position_targets(q[None])
        r.command = q
        r.step()
        self.checks.observe(tick)

    def read(self):
        r = self.runtime.robot
        return tuple(f().numpy()[0] for f in (r.get_dof_positions,r.get_dof_velocities,r.get_dof_efforts))

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        r = self.runtime
        self.visuals.update(r.last["source_rotation"],
                            receiver_present=r.last["receiver_intercepts"])

    def close(self):
        self.runtime.close()


def create_session(seed):
    return launch(SIM, seed, Workcell)

