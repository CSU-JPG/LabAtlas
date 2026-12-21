"""Pure joint-drive feedback controller for Galaxea R1 in illuminance_distance."""
from __future__ import annotations

import math
from xml.etree import ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaacsim.core.experimental.prims import Articulation, RigidPrim

from pathlib import Path
from . import motors
from .stage import METER_BODY, ROBOT_GEOM

GEOM = ROBOT_GEOM + "/"


def rotation(q_wxyz) -> np.ndarray:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()


def rz(degrees: float) -> np.ndarray:
    return Rotation.from_euler("z", degrees, degrees=True).as_matrix()


def yawof(q_wxyz) -> float:
    return math.atan2(
        2.0 * (q_wxyz[0] * q_wxyz[3] + q_wxyz[1] * q_wxyz[2]),
        1.0 - 2.0 * (q_wxyz[2] * q_wxyz[2] + q_wxyz[3] * q_wxyz[3]),
    )


def wrap(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


def _vec(node, key: str, default: str) -> np.ndarray:
    return np.fromstring(node.get(key, default), sep=" ")


class ArmIK:
    def __init__(self, side: str, urdf):
        joints = [urdf.find(f".//joint[@name='{side}_arm_joint{k}']") for k in range(1, 7)]
        self.offset = [_vec(j.find("origin"), "xyz", "0 0 0") for j in joints]
        self.mount = [
            Rotation.from_euler("xyz", _vec(j.find("origin"), "rpy", "0 0 0")).as_matrix()
            for j in joints
        ]
        self.axes = [_vec(j.find("axis"), "xyz", "0 0 1") for j in joints]
        self.limits = tuple(
            np.array([float(j.find("limit").get(k)) for j in joints]) for k in ("lower", "upper")
        )
        j = urdf.find(f".//joint[@name='{side}_gripper_joint']/origin")
        self.tip = _vec(j, "xyz", "0 0 0") + np.array([0.077, 0.0, 0.0])
        self.rng = np.random.default_rng(43)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.zeros(3)
        r = np.eye(3)
        for off, m, a, val in zip(self.offset, self.mount, self.axes, q):
            p = p + r @ off
            r = r @ m @ Rotation.from_rotvec(val * a).as_matrix()
        return p + r @ self.tip, r

    def solve(self, pos: np.ndarray, orient: np.ndarray, prev: np.ndarray) -> np.ndarray:
        def error(q):
            tip, r = self.fk(q)
            return np.r_[tip - pos, 0.30 * Rotation.from_matrix(orient.T @ r).as_rotvec()]

        lo, hi = self.limits
        best = None
        for idx in range(14):
            if idx == 0:
                guess = prev
                nfev = 260
            elif idx <= 5:
                guess = prev + self.rng.normal(0.0, 0.08, size=prev.shape)
                nfev = 180
            else:
                guess = self.rng.uniform(lo + 0.002, hi - 0.002)
                nfev = 140
            sol = least_squares(
                error,
                np.clip(guess, lo + 1e-6, hi - 1e-6),
                bounds=(lo, hi),
                max_nfev=nfev,
                ftol=5e-8,
                gtol=1e-8,
                xtol=5e-8,
            )
            err = float(np.linalg.norm(sol.fun))
            jump = float(np.max(np.abs(sol.x - prev)))
            # Prefer continuous-branch solutions; accept warm-start immediately when within 3.5 mm
            if idx == 0 and err < 0.0035:
                return sol.x
            if err < 0.0015 and jump < 0.35:
                return sol.x
            score = err + (0.05 if jump > 0.40 else 0.0)
            if best is None or score < best[0]:
                best = (score, err, sol)
        if best[1] > 0.006:
            raise RuntimeError(f"IK error {best[1]:.4f} at local TCP {pos.tolist()}")
        return best[2].x


class Control:
    def __init__(self, rt, cfg):
        self.rt, self.cfg = rt, cfg
        self.arm = Articulation(GEOM + "base_link")
        self.names = list(self.arm.dof_names)
        self.urdf = ET.parse(Path(__file__).with_name("kinematics.urdf"))
        self.ik = {s: ArmIK(s, self.urdf) for s in ("left", "right")}

        # Precompute exact torso + initial arm pose + tucked left arm pose (facing slightly forward for camera!)
        self.torso_q = np.asarray(cfg["robot"]["torso_q_rad"], dtype=float)
        self.left_tucked_q = self._solve_base_tcp("left", [0.355, +0.340, 0.960], np.eye(3), prev=np.array([0.86, 1.96, -0.67, 2.45, 1.39, -1.79]))
        self.right_init_q = self._solve_base_tcp(
            "right", cfg["robot"]["init_tcp_base_m"], np.eye(3), prev=np.array([-1.20, 1.80, -0.50, 0.36, 1.47, -1.31])
        )

    def _urdf_link_fk(self, target_link: str, q_map: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        parent_of = {j.find("child").get("link"): j for j in self.urdf.findall(".//joint")}
        chain = []
        cur = target_link
        while cur in parent_of:
            j = parent_of[cur]
            chain.append(j)
            cur = j.find("parent").get("link")
        chain.reverse()
        p = np.array([0.0, 0.0, 0.04148])
        r = np.eye(3)
        for j in chain:
            org = j.find("origin")
            xyz = _vec(org, "xyz", "0 0 0") if org is not None else np.zeros(3)
            rpy = _vec(org, "rpy", "0 0 0") if org is not None else np.zeros(3)
            p = p + r @ xyz
            r = r @ Rotation.from_euler("xyz", rpy).as_matrix()
            if j.get("type") in ("revolute", "continuous"):
                ax = _vec(j.find("axis"), "xyz", "0 0 1")
                r = r @ Rotation.from_rotvec(q_map.get(j.get("name"), 0.0) * ax).as_matrix()
        return p, r

    def _solve_base_tcp(self, side: str, tcp_base_xyz, rot_base: np.ndarray, prev=None) -> np.ndarray:
        q_map = {f"torso_joint{i}": float(self.torso_q[i - 1]) for i in range(1, 5)}
        bp, br = self._urdf_link_fk(f"{side}_arm_base_link", q_map)
        if prev is None:
            raise ValueError("Supply the prepared initial joint seed")
        return self.ik[side].solve(br.T @ (np.asarray(tcp_base_xyz, float) - bp), br.T @ rot_base, prev)

    def initialize_start_state(self) -> None:
        """Set exact initial joint positions and place lux meter cleanly between right G1 fingers at t=0.

        Only called ONCE at initialization (t=0) before physics execution starts.
        """
        q_init = {n: 0.0 for n in motors.STEER + motors.WHEELS}
        q_init.update(zip(motors.TORSO, self.torso_q.tolist()))
        q_init.update(zip(motors.ARM_NAMES["left"], self.left_tucked_q.tolist()))
        q_init.update(zip(motors.ARM_NAMES["right"], self.right_init_q.tolist()))
        q_init.update({n: 0.015 for n in motors.FINGERS["left"]})
        # Start right fingers right at 40.0 mm (0.5 mm clearance per side around 39.0 mm Hioki FT3425)
        q_init.update({n: 0.0200 for n in motors.FINGERS["right"]})

        indices = [self.names.index(n) for n in q_init]
        vals = [[q_init[n] for n in q_init]]
        self.arm.set_dof_positions(vals, dof_indices=indices)
        self.arm.set_dof_velocities([[0.0] * len(indices)], dof_indices=indices)

        targets = dict(q_init)
        closed_half = float(self.cfg["robot"]["grip_closed_gap_m"]) / 2.0
        for n in motors.FINGERS["right"]:
            targets[n] = closed_half
        self.initial_targets = targets
        motors.set_positions(self.arm, targets)
        self.arm.set_dof_velocity_targets([[0.0, 0.0, 0.0]], dof_indices=[self.names.index(n) for n in motors.WHEELS])

        # Step once (without counting as episode step? No, read actual right TCP after setting DOFs!)
        self.rt.sim.step(render=False)
        self.rt.clear_pose_cache()
        tcp_w, _ = self.tcp("right")
        goff = float(self.cfg["robot"]["grip_height_offset_m"])
        yoff = float(self.cfg["robot"].get("grip_y_offset_m", 0.0))
        meter_pos = np.array([[tcp_w[0], tcp_w[1] + yoff, tcp_w[2] - goff]], dtype=float)
        meter_quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=float)  # wxyz identity (-X sensor faces lamp!)
        meter_prim = RigidPrim(METER_BODY)
        meter_prim.set_world_poses(positions=meter_pos, orientations=meter_quat)
        meter_prim.set_velocities(linear_velocities=np.zeros((1, 3), dtype=float), angular_velocities=np.zeros((1, 3), dtype=float))
        self.rt.clear_pose_cache()

    def q(self, names: list[str]) -> np.ndarray:
        vals = self.arm.get_dof_positions().numpy()[0]
        return np.array([vals[self.names.index(n)] for n in names], dtype=float)

    def grip_width(self, side: str) -> float:
        return float(np.sum(self.q(motors.FINGERS[side])))

    def base_state(self) -> tuple[np.ndarray, float]:
        p, q = self.rt.pose(GEOM + "base_link")
        return p[:2].copy(), yawof(q)

    def tcp(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.rt.pose(GEOM + side + "_gripper_link")
        r = rotation(q)
        return p + r @ np.array([0.077, 0.0, 0.0]), r

    def arm_base(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        p, q = self.rt.pose(GEOM + side + "_arm_base_link")
        return p, rotation(q)

