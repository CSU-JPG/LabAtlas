"""Replay 040 with measured rinsing and reseating in the private expert run."""

import json
import math
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd
from scipy.interpolate import CubicSpline

from simbench.client import RobotClient


TASK_SIM = Path("/opt/labatlas/tasks/rotational_viscometer_glycerol/environment/sim")
STATE = Path("/tmp/labatlas-trial/oracle-040.json")
TOOL = (0., 0., .1337)
RINSE_START = 29890
RETURN_START = 33620
WITHDRAWN = 34789
SLEEVE_CLOSED = 35715


def matrix(state, name):
    rows = np.asarray(state[name], dtype=float)
    if rows.shape != (4, 4) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid measured {name} transform")
    return Gf.Matrix4d(*rows.ravel())


def position(transform):
    return np.asarray(transform.ExtractTranslation(), dtype=float)


def pose(transform):
    return position(transform), np.asarray(transform.ExtractRotationMatrix()).T


class Expert:
    def __init__(self, robot, stage, setup, archive, state_path=STATE):
        from model.dimensions import COUPLER_SEAM, ROTOR_MARK, ROTOR_TIP, ROTOR_TOP
        from model.ur5e_ik import JOINT_NAMES, UR5eRobotiqIK, make_tool_rotation

        spec = robot.spec()
        self.names = archive["joint_names"].tolist()
        self.hz = int(archive["physics_hz"])
        self.q = archive["positions_rad"]
        self.dq = archive["velocity_rad_s"]
        self.profiles = archive["drive_profile"]
        profiles = spec["actions"]["joint_position"]["drive_profile"]
        if (archive["task_id"].item() != spec["task_id"] or self.hz != spec["physics_hz"]
                or self.hz != 240 or self.names != [*JOINT_NAMES, "finger_joint"]
                or set(self.names) != set(spec["joint_limits_rad"])
                or self.q.shape != (67227, len(self.names)) or self.dq.shape != self.q.shape
                or archive["is_position"].shape != (len(self.q),) or not archive["is_position"].all()
                or self.profiles.shape != (len(self.q),) or not set(self.profiles.tolist()) <= profiles.keys()):
            raise ValueError("The expert tape does not match this viscometer")
        self.lower, self.upper = np.asarray([spec["joint_limits_rad"][name] for name in self.names]).T
        self.speed_limits = np.asarray([spec["joint_velocity_limits_rad_s"][name] for name in self.names])
        self.robot, self.state_path = robot, state_path
        self.tick, self.target, self.profile = 0, self.q[0].copy(), None
        self.ik = UR5eRobotiqIK(stage, setup["root"])
        self.front = make_tool_rotation((0, 1, 0), (1, 0, 0))
        self.table = setup["configuration"]["scene"]["table_z_m"]
        self.drain_duration = setup["configuration"]["process"]["drain_duration_s"]
        self.seam = ROTOR_TOP - COUPLER_SEAM
        self.mark = ROTOR_MARK - ROTOR_TOP
        self.tip = ROTOR_TIP - ROTOR_TOP

    def read(self):
        state = json.loads(self.state_path.read_text())
        if state["tick"] != self.tick:
            raise RuntimeError(f"Oracle readback tick {state['tick']} differs from executed tick {self.tick}")
        return state

    def submit(self, q, dq, profiles=None):
        clipped = np.clip(q, self.lower, self.upper)
        limited = np.clip(dq, -self.speed_limits, self.speed_limits)
        if (not np.isfinite(q).all() or not np.isfinite(dq).all()
                or np.max(np.abs(clipped - q)) > 1e-5 or np.max(np.abs(limited - dq)) > 1e-5):
            raise ValueError("An expert target exceeds the public joint limits")
        for start in range(0, len(q), 16):
            end = min(start + 16, len(q))
            batch = []
            profile = self.profile
            for i in range(start, end):
                action = {
                    "type": "joint_position", "steps": 1,
                    "positions_rad": dict(zip(self.names, clipped[i].tolist(), strict=True)),
                    "velocity_rad_s": dict(zip(self.names, limited[i].tolist(), strict=True)),
                }
                if profiles is not None and profiles[i] != profile:
                    profile = str(profiles[i])
                    action["drive_profile"] = profile
                batch.append(action)
            result = self.robot.submit(batch)
            tick = self.tick + len(batch)
            if result["executed_rows"] != len(batch) or result["executed_steps"] != tick:
                raise RuntimeError(f"Expert actions stopped at tick {result['executed_steps']}, expected {tick}")
            self.tick, self.target, self.profile = tick, clipped[end - 1].copy(), profile
            if self.tick % (10 * self.hz) < len(batch):
                print(f"Expert physics {self.tick / self.hz:.1f} s", flush=True)

    def replay(self, start, end):
        self.submit(self.q[start:end], self.dq[start:end], self.profiles[start:end])

    def qpath(self, knots, seconds, jaw=None):
        knots = np.asarray([self.target[:6], *knots])
        curve_time = np.linspace(0., seconds, len(knots))
        curve = CubicSpline(curve_time, knots, axis=0, bc_type="clamped")
        speed = curve(np.linspace(0., seconds, max(15, round(seconds * self.hz) + 1)), 1)
        factor = max(1., float(np.max(np.abs(speed))) / math.radians(116.))
        count = max(2, math.ceil(seconds * factor * self.hz))
        fraction = np.arange(1, count + 1) / count
        time = seconds * fraction
        opening = self.target[6]
        if jaw is not None:
            opening = opening + (math.radians(jaw) - opening) * fraction**2 * (3 - 2 * fraction)
        else:
            opening = np.full(count, opening)
        self.submit(np.column_stack((curve(time), opening)),
                    np.column_stack((curve(time, 1) * seconds * self.hz / count, np.zeros(count))))

    def hold(self, seconds):
        targets = np.tile(self.target, (math.ceil(seconds * self.hz), 1))
        self.submit(targets, np.zeros_like(targets))

    def posepath(self, targets, seconds):
        q = np.rad2deg(self.target[:6])
        knots = []
        for point, rotation in targets:
            q = self.ik.solve(point, rotation, q, TOOL, min_elbow_z=self.table + .095,
                              min_w1_z=self.table + .028, min_w2_z=self.table + .022)
            knots.append(np.deg2rad(q))
        self.qpath(knots, seconds)

    def move(self, point, rotation, seconds):
        self.posepath([(point, rotation)], seconds)

    def held_rotor(self, state):
        tcp, rotor = matrix(state, "tcp"), matrix(state, "rotor")
        work = state["process"]
        if (work["coupler"] != "detached" or work["motor_on"]
                or np.linalg.norm(position(tcp) - position(rotor)) > .035):
            raise RuntimeError("The detached spindle is no longer held at the tool")
        return tcp, rotor

    def rinse_pose(self, immersed):
        state = self.read()
        tcp, rotor = self.held_rotor(state)
        rinse = state["process"]["cups"]["Rinse"]
        x, y, floor = rinse["xyz_m"]
        level = rinse["surface_z_m"] - .004 if immersed else rinse["rim_z_m"] + .018
        if immersed and level - (self.mark - self.tip) <= floor + .014:
            raise RuntimeError("The measured rinse water is too shallow for the spindle")
        up = Gf.Vec3d(0., 0., 1.)
        axis = rotor.TransformDir(up)
        correction = Gf.Matrix4d(1.).SetRotate(Gf.Rotation(axis, up))
        goal = Gf.Matrix4d(rotor).SetTranslateOnly(Gf.Vec3d(0.)) * correction
        axial = self.mark if immersed else self.tip
        goal.SetTranslateOnly(Gf.Vec3d(x, y, level) - goal.TransformDir(up * axial))
        return pose(tcp * rotor.GetInverse() * goal)

    def finish_rinse(self):
        if not self.read()["wash_completed"]:
            print("Rinse missed on the recorded path. Use measured water level and spindle pose.", flush=True)
            for _ in range(3):
                self.move(*self.rinse_pose(immersed=True), 1.33)
                for section in np.array_split(np.linspace(0., 1., 41)[1:], 4):
                    mark, attitude = self.rinse_pose(immersed=True)
                    path = []
                    for u in section:
                        lead = min(u / .13, (1 - u) / .13, 1.)
                        radius = .014 * lead**2 * (3 - 2 * lead)
                        theta = 4 * np.pi * u
                        path.append((mark + [radius * np.cos(theta), radius * np.sin(theta), 0.], attitude))
                    self.posepath(path, 1.6)
                if self.read()["wash_completed"]:
                    break
            else:
                raise RuntimeError("The spindle is still not rinsed after three measured attempts")
        for _ in range(3):
            if self.read()["process"]["drain_s"] >= self.drain_duration:
                return
            self.move(*self.rinse_pose(immersed=False), 1.18)
            self.hold(self.drain_duration + .7)
        if self.read()["process"]["drain_s"] < self.drain_duration:
            raise RuntimeError("The spindle did not drain above the rinse cup")

    def spindle_fit(self, state):
        shaft, rotor, tcp = (matrix(state, name) for name in ("shaft", "rotor", "tcp"))
        goal = Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(0., 0., self.seam)) * shaft
        point, attitude = pose(tcp * rotor.GetInverse() * goal)
        direction = np.asarray(shaft.TransformDir(Gf.Vec3d(0., -1., 0.)))
        return point, attitude, direction

    def require_coupler(self, expected, phase):
        observed = self.read()["process"]["coupler"]
        if observed != expected:
            raise RuntimeError(f"{phase}: the spindle is {observed}, expected {expected}")

    def reseat(self, way):
        state = self.read()
        self.held_rotor(state)
        if state["process"]["sleeve_lift_m"] <= .008:
            raise RuntimeError("The quick-connect sleeve is too low to receive the spindle")
        target, attitude, direction = self.spindle_fit(state)
        pre = target + direction * .025
        clear = way.copy()
        clear[2] = max(clear[2], pre[2] + .014)
        self.posepath([(clear, self.front), (pre, attitude)], 1.62)
        for attempt in range(1, 4):
            state = self.read()
            self.held_rotor(state)
            target, attitude, direction = self.spindle_fit(state)
            self.move(target - direction * .0006, attitude, 1.25)
            self.hold(.24)
            state = self.read()
            print(f"Spindle seat attempt {attempt}: {state['process']['coupler']}", flush=True)
            if state["process"]["coupler"] == "guided":
                break
        else:
            raise RuntimeError("The spindle did not seat while held after three measured attempts")
        self.qpath([self.target[:6]], .20, 43.)
        self.hold(.18)
        self.require_coupler("guided", "Easing the grip")
        self.qpath([self.target[:6]], .62, 0.)
        self.hold(.18)
        self.require_coupler("guided", "Opening the grip")
        point = position(matrix(self.read(), "tcp")) + [0., -.066, 0.]
        self.move(point, attitude, .57)
        self.require_coupler("guided", "Withdrawing the fingers")
        self.qpath([self.q[WITHDRAWN - 1, :6]], .45, 0.)
        self.require_coupler("guided", "Rejoining the recorded path")

    def run(self):
        self.read()
        self.replay(0, RINSE_START)
        way = position(matrix(self.read(), "tcp")) + [0., -.093, .018]
        self.replay(RINSE_START, RETURN_START)
        self.finish_rinse()
        self.reseat(way)
        self.replay(WITHDRAWN, SLEEVE_CLOSED)
        self.require_coupler("closed", "Locking the spindle")
        self.replay(SLEEVE_CLOSED, len(self.q))
        print(f"Completed {self.tick} expert physics ticks", flush=True)


def main():
    sys.path.insert(0, str(TASK_SIM))
    scene = TASK_SIM / "scene/initial_scene.usdc"
    stage = Usd.Stage.Open(str(scene))
    if not stage or stage.GetCompositionErrors():
        raise RuntimeError("The frozen viscometer scene could not be loaded for inverse kinematics")
    setup = json.loads(scene.with_suffix(".json").read_text())
    robot = RobotClient("http://127.0.0.1:8080", use_proxy=False, timeout=600)
    with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
        Expert(robot, stage, setup, archive).run()


if __name__ == "__main__":
    main()
