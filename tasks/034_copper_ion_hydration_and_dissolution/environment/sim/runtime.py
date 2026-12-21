"""Run the frozen copper sulfate and sand workcell using physical joint commands."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simbench.workcell.native_session import launch


class ArmChain:
    def __init__(self, kin):
        self.kin = kin

    def forward(self, q):
        p, r = self.kin.forward(q)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = r.as_matrix(), p
        return transform


class Checks:
    def __init__(self, cfg, process, cups, tubes):
        self.cfg, self.process = cfg, process
        self.cup_start = {name: p.copy() for name, (p, _) in cups.items()}
        self.tube_start = {name: p.copy() for name, (p, _) in tubes.items()}
        self.criteria = ("copper_added", "sand_added", "copper_water", "sand_water", "compared")
        self.passed = {}
        self.latest = {key: {} for key in self.criteria}
        self._ticks = {key: 0 for key in self.criteria}
        self.dry_ticks = self.compare_ticks = 0
        self.dry_control_time_s = None
        self.sand_dry_too_early = False
        self.sand_water_too_early = False
        self.tubes_displaced = False

    def record(self, key, valid, tick, evidence, *, duration_s=0., dynamic=False):
        hz = self.cfg["physics_hz"]
        self.latest[key] = dict(evidence, tick=tick, time_s=tick/hz,
                                status="passed" if valid else "failed")
        self._ticks[key] = self._ticks.get(key, 0) + 1 if valid else 0
        required = max(1, int(np.ceil(duration_s * hz)))
        if valid and self._ticks[key] >= required:
            self.passed.setdefault(key, dict(self.latest[key], condition_duration_s=self._ticks[key]/hz))
            if key == "sand_added" and self.dry_control_time_s is None:
                self.dry_control_time_s = tick/hz
        elif dynamic:
            self.passed.pop(key, None)

    def result(self):
        checks = {}
        for key in self.criteria:
            evidence = self.passed.get(key, self.latest.get(key, {}))
            passed = key in self.passed
            checks[key] = {"passed": passed,
                           "evidence": {**evidence, "status": "passed" if passed else "failed"}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()),
                "scoring_checks": checks}

    def update(self, tick, cups, tubes):
        cfg, p = self.cfg, self.process
        hz = cfg["physics_hz"]
        dry = p.dry
        mass_g = {name: float(dry.received[name][name]) for name in ("S1", "S2")}
        water_ml = {name: float(p.received[name][name]) for name in ("S1", "S2")}
        solid_g = {name: float(dry.volume_g(name)*(1-p.dissolved[name])) for name in ("S1", "S2")}
        water_cross = max(p.received["S1"]["S2"], p.received["S2"]["S1"])
        solid_cross = max(dry.received["S1"]["S2"], dry.received["S2"]["S1"])
        dose = {name: abs(water_ml[name]-cfg["target_water_ml"]) <= cfg["water_tolerance_ml"]
                for name in water_ml}
        dry_dose = {name: abs(mass_g[name]-cfg["target_dry_g"]) <= cfg["dry_tolerance_g"]
                    for name in mass_g}
        dry_only = max(p.volume(name) for name in water_ml) < cfg["water_before_limit_ml"]

        if "copper_added" not in self.passed and mass_g["S2"] > cfg["cross_solid_g"]:
            self.sand_dry_too_early = True
        if "copper_water" not in self.passed and water_ml["S2"] >= cfg["water_before_limit_ml"]:
            self.sand_water_too_early = True

        self.dry_ticks = (self.dry_ticks + 1 if "copper_added" in self.passed
                          and all(dry_dose.values()) and dry_only else 0)
        visually_different = (
            p.dissolved["S1"] >= cfg["copper_dissolved_min_fraction"]
            and solid_g["S2"] >= cfg["sand_min_g"] and p.colour("S2") == (1., 1., 1.)
        )
        cup_shift = max(np.linalg.norm(position-self.cup_start[name])
                        for name, (position, _) in cups.items())
        tube_shift = max(np.linalg.norm(position-self.tube_start[name])
                         for name, (position, _) in tubes.items())
        cups_back = cup_shift <= cfg["cup_return_m"] and all(
            rotation.apply([0, 0, 1])[2] >= cfg["cup_upright_cos"] for _, rotation in cups.values()
        )
        self.tubes_displaced |= bool(tube_shift > cfg["tube_seating_m"])
        valid_tubes = not self.tubes_displaced
        clean_samples = water_cross <= cfg["cross_water_ml"] and solid_cross <= cfg["cross_solid_g"]
        stable = cups_back and valid_tubes and clean_samples and all(dose.values()) and visually_different
        comparison_ready = (
            "copper_water" in self.passed and "sand_water" in self.passed
            and self.dry_control_time_s is not None
            and tick/hz - self.dry_control_time_s >= cfg["final_comparison_s"]
        )
        self.compare_ticks = self.compare_ticks + 1 if comparison_ready and stable else 0
        evidence = {
            "tick": tick, "time_s": tick/hz, "dry_g": mass_g, "water_ml": water_ml,
            "remaining_solid_g": solid_g, "cross_water_ml": float(water_cross),
            "cross_solid_g": float(solid_cross),
            "dissolved_fraction": {name: float(value) for name, value in p.dissolved.items()},
            "cup_shift_m": float(cup_shift), "tube_shift_m": float(tube_shift),
            "dry_comparison_s": self.dry_ticks/hz, "final_comparison_s": self.compare_ticks/hz,
            "sand_dry_too_early": self.sand_dry_too_early,
            "sand_water_too_early": self.sand_water_too_early, "tubes_displaced": self.tubes_displaced,
        }
        self.record("copper_added", dry_dose["S1"] and dry_only and clean_samples and valid_tubes,
                    tick, evidence)
        self.record("sand_added", (not self.sand_dry_too_early and all(dry_dose.values())
                    and dry_only and self.dry_ticks >= hz*cfg["dry_comparison_s"]
                    and clean_samples and valid_tubes), tick, evidence)
        self.record("copper_water", (dose["S1"] and mass_g["S1"] > 0
                    and p.dissolved["S1"] >= cfg["copper_dissolved_min_fraction"]
                    and clean_samples and valid_tubes), tick, evidence)
        self.record("sand_water", (not self.sand_water_too_early and dose["S2"] and mass_g["S2"] > 0
                    and solid_g["S2"] >= cfg["sand_min_g"]
                    and clean_samples and valid_tubes), tick, evidence)
        self.record("compared", (comparison_ready and self.compare_ticks >= hz*cfg["final_comparison_s"]
                    and stable), tick, evidence, dynamic=True)


class Workcell:
    def __init__(self, app, path, setup):
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from model.dry_transfer import DryTransfer
        from model.pour import RobotGeometry
        from model.process import Process
        from model.robot import Control, Kinematics
        from model.scene import CUP, TUBE
        from model.visuals import Visuals

        self.timeline = omni.timeline.get_timeline_interface()
        self.sim = SimulationManager
        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(path)):
            raise RuntimeError(f"Cannot open frozen workcell: {path}")
        self.stage = ctx.get_stage()
        cfg, meta = setup["source_config"], setup["apparatus"]
        self.cup_paths, self.tube_paths = CUP, TUBE
        kin = Kinematics(self.stage)
        self.timeline.set_auto_update(False)
        self.sim.switch_physics_engine("physx")
        if not self.sim.get_physics_scenes():
            self.sim.set_default_physics_scene("/World/Physics")
        self.timeline.play()
        self.timeline.commit_silently()
        self.sim.setup_simulation(dt=1/setup["physics_hz"], device="cpu")
        self.sim.initialize_physics()
        self.sim.step(steps=1, update_fabric=False)
        self.arm = Control(self.stage,kin,cfg["robot"])
        self.arm.initialize(meta["home_q_rad"])
        self.objects = RigidPrim(list(CUP.values())+list(TUBE.values()))
        for _ in range(300):
            self.arm.command()
            self.sim.step(steps=1, update_fabric=False)
        self.cups, self.tubes = self.read_vessels()
        self.names = [str(p).rsplit("/",1)[1] for p in self.arm.view.dof_paths[0]]
        self.home = np.empty(len(self.names), dtype=float)
        self.home[self.arm.arm], self.home[self.arm.jaw] = self.arm.target, self.arm.grip
        self.kinematic_chains = {"right":ArmChain(kin)}
        self.drive_profiles = {}
        geometry = RobotGeometry(self.stage, self.sim)
        self.dry = DryTransfer(cfg,meta,geometry)
        self.process = Process(cfg,meta,geometry,self.dry)
        self.checks = Checks(setup["score_limits"],self.process,self.cups,self.tubes)
        self.visuals = Visuals(self.stage,self.process)
        self.refresh_visuals()

    def read_vessels(self):
        pos, quat = self.objects.get_world_poses()
        xyz = pos.numpy().astype(float)
        rot = Rotation.from_quat(np.roll(quat.numpy().astype(float),-1,axis=1))
        vessels = {path:(p,r) for path,p,r in zip(self.objects.paths,xyz,rot)}
        return tuple({n:vessels[path] for n,path in group.items()}
                     for group in (self.cup_paths,self.tube_paths))

    def advance(self, q, dq, tick):
        self.arm.target, self.arm.grip = q[self.arm.arm], q[self.arm.jaw[0]]
        self.arm.command()
        self.sim.step(steps=1, update_fabric=False)
        self.cups,self.tubes = self.read_vessels()
        self.dry.advance(tick,self.cups,self.tubes)
        self.process.advance(tick,self.cups,self.tubes)
        self.checks.update(tick,self.cups,self.tubes)

    def read(self):
        view = self.arm.view
        return tuple(f().numpy()[0] for f in
                     (view.get_dof_positions,view.get_dof_velocities,view.get_dof_efforts))

    def read_hands(self):
        p,r = self.arm.pose()
        return {"right":{"position_m":p.tolist(), "quaternion_wxyz":np.roll(r.as_quat(),1).tolist()}}, {
            "right":self.arm.kin.gap(self.arm.current()[-1])}

    def update_usd(self):
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)

    def refresh_visuals(self):
        self.visuals.update(self.process,self.cups)

    def close(self):
        self.timeline.stop()
        self.timeline.commit()


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,Workcell,warm_before_physics=True,create_new_stage=False)

