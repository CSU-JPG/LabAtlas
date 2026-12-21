"""Expose the native twin PiPER drives and sample the floating apparatus."""
from pathlib import Path

import numpy as np

from simbench.workcell.native_session import launch, pose

I0 = np.array([0],dtype=np.int32)


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.physics.tensors
        import omni.usd
        from pxr import UsdGeom, UsdPhysics
        from model.physical import Experiment, HANDS, ROBOTS
        from model.launch import prepare
        from scoring import Scoring

        self.ctx = omni.usd.get_context()
        if not self.ctx.open_stage(str(path)):
            raise RuntimeError("Could not open the frozen floating-body scene")
        app.update()
        self.stage = self.ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        for key, value in setup["render"].items():
            carb.settings.get_settings().set(key, value)

        self.experiment = Experiment(self.stage)
        prepare(self.stage,setup["launch_angles_deg"])
        self.experiment.record_hull_loads()
        self.experiment.start()
        self.checks = Scoring(self.experiment.detent.tracks, self.experiment.water_z,
                              setup["hull_dimensions_m"], setup["assembly_mass_kg"])
        self.checks.update(self.experiment.observe())
        self.view = omni.physics.tensors.create_simulation_view("numpy",stage_id=self.ctx.get_stage_id())
        self.views = {}
        self.names = list(setup["home"])
        self.home = np.array([setup["home"][n] for n in self.names])
        self.cache = UsdGeom.XformCache()
        path_names = {p:n for n,p in setup["joints"].items()}
        self.targets = {}
        for side, root in ROBOTS.items():
            arm = self.view.create_articulation_view(root + "/root_joint")
            by_name = {path_names[str(p)]:i for i,p in enumerate(arm.dof_paths[0]) if str(p) in path_names}
            order = [self.names[i] for i,n in enumerate(self.names) if n in by_name]
            self.views[side] = arm, [by_name[n] for n in order]
            drives = [str(a.GetPrimPath()) for a in self.experiment.drives[side]]
            self.targets[side] = [self.names.index(path_names[p]) for p in drives]
        self.hands = HANDS

    def read(self):
        return tuple(np.concatenate([getattr(arm, getter)()[0, ids]
                                    for arm, ids in self.views.values()])
                     for getter in ("get_dof_positions","get_dof_velocities","get_dof_projected_joint_forces"))

    def read_hands(self):
        self.cache.Clear()
        poses, openings = {}, {}
        for side, hand in self.hands.items():
            root = hand.rsplit("/", 1)[0]
            frames = [np.asarray(self.cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))).T
                      for path in (hand,root+"/thumb_distal_Link",root+"/index_distal_Link")]
            poses[side] = pose(frames[0])
            openings[side] = float(np.linalg.norm(frames[1][:3,3]-frames[2][:3,3]))
        return poses, openings

    def advance(self, q, _dq, tick):
        self.experiment.advance({side:q[ids] for side,ids in self.targets.items()})
        if len(self.checks.done) < len(self.checks.steps):
            self.checks.update(self.experiment.observe())

    def update_usd(self):
        pass

    def refresh_visuals(self):
        pass

    def close(self):
        self.experiment.contact_subscription = None
        self.experiment.hull_load_subscription = None
        self.experiment.physx.reset_simulation()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,warm_before_physics=True)
