"""Frozen ammonia fountain workcell, public kinematics, and streamed scoring."""
from pathlib import Path

import numpy as np

from simbench.workcell.native_session import NativeSession, launch, pose


def build(app, path, setup):
    from omni.kit.async_engine import run_coroutine
    from model.cell import Workcell

    pending = run_coroutine(Workcell.open(path, setup))
    while not pending.done():
        app.update()
    return pending.result()


class FountainSession(NativeSession):
    def kinematics(self, request):
        cell = self.workcell
        side = request["side"]
        if request["op"] == "fk":
            p, rotation = cell.kin.forward(side, request["q"])
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = np.asarray(p).ravel()
            return {"pose": pose(transform)}
        target = request["pose"]
        seed = request.get("seed")
        if seed is None:
            seed = cell.read()[0][cell.meta["robot"]["indices"][side]["arm"]]
        q, valid = cell.kin.solve(side, target["position_m"], target["quaternion_wxyz"], seed)
        return {"ok": True, "q": q.tolist()} if valid else {"ok": False}


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True,
                  session_type=FountainSession, create_new_stage=False)
