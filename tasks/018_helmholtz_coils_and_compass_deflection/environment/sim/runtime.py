"""Frozen Helmholtz workcell and measured instrument state."""

import math
from pathlib import Path

import numpy as np

from scoring import Checks
from simbench.workcell.native_session import DT, HZ, PandaWorkcell, launch

SIM = Path(__file__).resolve().parent
APPARATUS = "/World/Apparatus"
DETENT_DEG = 23
CURRENT_A = .031
COIL = {"current_a": CURRENT_A, "turns_per_coil": 200, "coil_radius_m": .205, "earth_uT": 26}


class Workcell(PandaWorkcell):
    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdPhysics
        from model.circuit import CoilCircuit

        super().__init__(app, path, setup)
        self.compass = RigidPrim(APPARATUS + "/Compass")
        self.lever = RigidPrim(APPARATUS + "/Lever")
        self.selector = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(APPARATUS + "/SelectorJoint"), "angular")
        self.detent = 0
        self.coil = CoilCircuit(self.stage, COIL)
        self.origin = np.array(setup["origin_m"])
        self.checks = Checks(self.coil)

    def advance(self, q, dq, step):
        self.drive(q, dq)
        if step <= HZ // 2:
            return
        point, rotation = (v.numpy()[0] for v in self.compass.get_world_poses())
        lever = self.lever.get_world_poses()[1].numpy()[0]
        angle = math.atan2(2 * float(lever[2]) * float(lever[0]), 1 - 2 * float(lever[2]) ** 2)
        detent = max(-1, min(1, round(math.degrees(angle) / DETENT_DEG)))
        if detent != self.detent:
            self.selector.GetTargetPositionAttr().Set(detent * DETENT_DEG)
            self.detent = detent
        self.coil.step(DT, angle, np.roll(rotation, -1), point)
        speed = float(np.linalg.norm(self.compass.get_velocities()[0].numpy()[0]))
        compass_up_z = 1.0 - 2.0 * (float(rotation[1]) ** 2 + float(rotation[2]) ** 2)
        self.checks.observe(step, point - self.origin, speed, math.degrees(angle), compass_up_z)


def create_session(seed):
    return launch(SIM, seed, Workcell)
