"""Native instrument controls with coupled liquid and rotor measurements."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simbench.workcell.native_session import launch


ORACLE_SCRIPT = Path("/opt/labatlas-oracle/simulator_solve.sh")
ORACLE_SNAPSHOT = Path("/tmp/labatlas-trial/oracle-040.json")


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from pxr import UsdPhysics
        from model.process import MODEL, Contacts, Instrument
        from model.ur5e_ik import UR5eRobotiqIK

        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(path)):
            raise RuntimeError("Cannot load the frozen viscometer")
        for _ in range(5):
            app.update()
        self.stage = ctx.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        cfg = setup["configuration"]
        self.dt = 1 / setup["physics_hz"]
        self.world = World(physics_dt=self.dt, rendering_dt=1/cfg["cameras"]["fps"],
                           stage_units_in_meters=1., physics_prim_path="/World/Physics", set_defaults=False)
        self.world.reset()
        self.robot = SingleArticulation(prim_path=setup["root"],name="UR5e")
        self.robot.initialize()
        for _ in range(cfg.get("initial_settle_steps", 100)):
            self.world.step(render=False)
        self.names = list(setup["joints"])
        self.indices = [list(self.robot.dof_names).index(n) for n in self.names]
        self.ik = UR5eRobotiqIK(self.stage, setup["root"])
        self.kinematic_chains = {"right": SimpleNamespace(forward=self.forward)}
        self.tcp_path = setup["arms"]["right"]["tcp"]
        self.pads = setup["pads"]
        self.finger_drive = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(setup["joints"]["finger_joint"]), "angular")
        self.force_limits = setup["grasp_profiles_nm"]
        self.drive_profiles = {key: f"Robotiq motor torque cap {value:g} Nm" for key, value in self.force_limits.items()}
        self.contacts = Contacts()
        self.process = Instrument(self.stage, cfg, self.contacts, visual=True, gpu=0)
        self.home = self.read()[0].copy()
        self.checks = Checks(self.process, cfg)
        for k, v in setup["render"].items():
            carb.settings.get_settings().set(k, v)
        self.oracle_poses = {}
        if ORACLE_SCRIPT.is_file():
            from pxr import UsdGeom

            paths = {"tcp": self.tcp_path, "rotor": MODEL + "/Rotor", "shaft": MODEL + "/Shaft"}
            self.oracle_poses = {name: UsdGeom.Xformable.Get(self.stage, path) for name, path in paths.items()}
            self._write_oracle_snapshot(0)

    def set_profile(self, name):
        self.finger_drive.GetMaxForceAttr().Set(self.force_limits[name])

    def forward(self, q):
        point, rotation = self.ik.fk_tool(np.asarray(q))
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = rotation, point
        return result

    def read(self):
        return tuple(np.asarray(fn(), dtype=float).ravel()[self.indices] for fn in (
            self.robot.get_joint_positions, self.robot.get_joint_velocities, self.robot.get_measured_joint_efforts))

    def read_hands(self):
        from pxr import UsdGeom

        cache = UsdGeom.XformCache()
        frame = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.tcp_path))
        q = frame.ExtractRotationQuat()
        pads = [cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(p)).ExtractTranslation() for p in self.pads]
        return {"right": {"position_m": list(frame.ExtractTranslation()),
                          "quaternion_wxyz": [q.GetReal(), *q.GetImaginary()]}}, {
            "right": float((pads[0] - pads[1]).GetLength())}

    def advance(self, q, dq, tick):
        from isaacsim.core.utils.types import ArticulationAction

        self.robot.apply_action(ArticulationAction(joint_positions=q, joint_velocities=dq,
                                                    joint_indices=self.indices))
        self.contacts.clear()
        self.world.step(render=False)
        state = self.process.step(self.dt)
        self.checks.observe(state, self.read_hands()[0]["right"]["position_m"])
        if self.oracle_poses:
            self._write_oracle_snapshot(tick)

    def _write_oracle_snapshot(self, tick):
        from pxr import Usd

        process = self.process
        state = process.last
        poses = {
            name: np.asarray(prim.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).tolist()
            for name, prim in self.oracle_poses.items()
        }
        reading = {
            "tick": tick,
            **poses,
            "process": {
                "coupler": state["coupler"],
                "sleeve_lift_m": state["sleeve_lift_m"],
                "wash_s": process.wash,
                "wash_travel_m": process.wash_travel,
                "drain_s": process.drain,
                "cups": state["cups"],
                "motor_on": state["motor_on"],
            },
            "wash_completed": bool(process.wash_completed),
        }
        pending = ORACLE_SNAPSHOT.with_suffix(".tmp")
        pending.write_text(json.dumps(reading, allow_nan=False), encoding="utf-8")
        pending.replace(ORACLE_SNAPSHOT)

    def update_usd(self):
        pass

    def refresh_visuals(self):
        self.process.update_visible_liquid()

    def close(self):
        from isaacsim.core.api import World

        self.contacts.subscription = None
        self.world.stop()
        World.clear_instance()


class Checks:
    IDS = ("immerse_a", "start_a", "measure_and_raise_a", "rinse_and_drain", "seat_b",
           "immerse_and_start_b", "measure_and_raise_b")

    def __init__(self, process, cfg):
        from model.dimensions import CARRIER_FLOOR

        self.process = process
        self.options = cfg["process"]
        self.initial_angle = process.last["wheel_angle_rad"]
        self.stand_start = np.asarray(process.last["stand_xyz_m"])
        self.spindle_center = np.asarray(cfg["instruments"]["viscometer"]["position_world_m"][:2])
        self.carrier_floor = cfg["scene"]["table_z_m"] + CARRIER_FLOOR
        self.detached = False
        self.b_stand_displacement_m = 0.
        self.last_tcp = None
        self.completed = {}

    @staticmethod
    def state_evidence(state):
        return {
            "sim_time_s": state["sim_time_s"], "head_height_m": state["head_above_stand_m"],
            "wheel_angle_rad": state["wheel_angle_rad"], "rpm": state["rpm_measured"],
            "sleeve_lift_m": state["sleeve_lift_m"], "rotor_tip_world_m": state["rotor_tip_xyz_m"],
            "motor_on": state["motor_on"], "power_connected": state["power_connected"],
            "A": state["cups"]["A"], "B": state["cups"]["B"], "coupler": state["coupler"],
        }

    def observe(self, state, position):
        from model.process import MODEL

        proc = self.process
        self.last_tcp = np.asarray(position)
        knob_distance = float(np.linalg.norm(self.last_tcp - state["knob_xyz_m"]))
        self.detached |= state["coupler"] == "detached"
        a, b = (proc.immersed(state, name) for name in ("A", "B"))
        stopped = not state["motor_on"]
        attached = state["coupler"] == "closed"
        key_released = state["key_depth_m"] < self.options["key_reset_travel_m"]
        tip_z = state["rotor_tip_xyz_m"][2]
        cups = state["cups"]
        a_pos, b_pos = (np.asarray(cups[name]["xyz_m"]) for name in ("A", "B"))
        b_centered = np.linalg.norm(b_pos[:2] - self.spindle_center) < .007
        a_clear = np.linalg.norm(a_pos[:2] - self.spindle_center) > .09
        carriers_supported = all(abs(p[2] - self.carrier_floor) < .002 for p in (a_pos, b_pos))
        wash_ok = self.detached and state["drain_s"] >= self.options["drain_duration_s"]
        if b and not stopped:
            drift = float(np.linalg.norm(np.asarray(state["stand_xyz_m"]) - self.stand_start))
            self.b_stand_displacement_m = max(self.b_stand_displacement_m, drift)
        readings = dict.fromkeys(("A", "B"))
        for sample, reading in proc.readings.items():
            if sample in readings and 10 <= reading["torque_percent"] <= 100:
                readings[sample] = reading
        conditions = (
            a and attached and stopped and knob_distance > .053 and not proc.contacts.on(MODEL + "/Knob")
            and abs(state["wheel_angle_rad"] - self.initial_angle) > 3.,
            a and attached and not stopped and key_released,
            readings["A"] is not None and stopped and tip_z > cups["A"]["rim_z_m"] + .006,
            wash_ok,
            self.detached and attached and b_centered and a_clear and carriers_supported,
            b and attached and not stopped and key_released,
            readings["B"] is not None and stopped and tip_z > cups["B"]["rim_z_m"] + .006
            and knob_distance > .14 and abs(state["rpm_measured"]) < .7,
        )
        evidence = self.state_evidence(state)
        evidence.update(wash_s=state["wash_s"], wash_travel_m=state["wash_travel_m"], drain_s=state["drain_s"],
                        spindle_was_detached=self.detached, key_released=key_released)
        for step, valid in zip(self.IDS, conditions):
            if valid and step not in self.completed:
                row = dict(evidence)
                if step in ("measure_and_raise_a", "measure_and_raise_b"):
                    row["reading"] = readings["A" if step.endswith("_a") else "B"]
                self.completed[step] = row
                print("Viscometer step", step, round(state["sim_time_s"], 3), flush=True)

    def result(self):
        proc = self.process
        last = proc.last
        fluid = proc.fluid.summary()
        clearance = last["rotor_tip_xyz_m"][2] - last["cups"]["B"]["rim_z_m"]
        b_quality = {
            "sample_b_contained": fluid["B"]["max_spilled_particles"] == 0,
            "sample_b_peak_stand_displacement_m": self.b_stand_displacement_m,
            "sample_b_max_cup_tilt_deg": proc.max_tilt["B"],
            "final_spindle_clearance_m": clearance,
            "final_rpm": last["rpm_measured"],
            "final_motor_on": last["motor_on"],
        }
        checks = {}
        for step in self.IDS:
            passed = step in self.completed
            evidence = dict(self.completed.get(step, self.state_evidence(last)))
            if step == "rinse_and_drain":
                evidence.update(spindle_was_detached=self.detached, wash_s=proc.wash,
                                wash_travel_m=proc.wash_travel, drain_s=proc.drain)
            if step in ("measure_and_raise_a", "measure_and_raise_b") and not passed:
                evidence["reading"] = proc.readings.get("A" if step.endswith("_a") else "B")
            if step == "measure_and_raise_b":
                passed = (passed and b_quality["sample_b_contained"] and self.b_stand_displacement_m < .004
                          and proc.max_tilt["B"] < self.options["max_cup_tilt_deg"] and not last["motor_on"]
                          and abs(last["rpm_measured"]) < .7 and clearance > .006)
                evidence.update(b_quality)
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(step["passed"] for step in checks.values()), "scoring_checks": checks}


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, Workcell, warm_before_physics=True,
                  create_new_stage=False)
