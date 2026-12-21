"""Exact analytical FK + damped least-squares 6-DOF IK + smooth minimum-jerk planner for ARX X5."""
from __future__ import annotations

import math
import numpy as np

# Exact joint transforms extracted from assets/robots/arx_x5/X5/X5.usda (Side=right, EE=Gripper_2025)
JOINT_NAMES = [
    'right_joint1',
    'right_joint2',
    'right_joint3',
    'right_joint4',
    'right_joint5',
    'right_joint6',
]

JOINT_LIMITS_RAD = np.array([
    [math.radians(-162.0), math.radians(177.0)],
    [math.radians(2.0), math.radians(205.0)],
    [math.radians(2.0), math.radians(176.0)],
    [math.radians(-88.0), math.radians(88.0)],
    [math.radians(-88.0), math.radians(88.0)],
    [math.radians(-88.0), math.radians(88.0)],
], dtype=np.float64)

# TCP pad center in /X5/ee frame (verified from Gripper_2025 link7/link8 tip pad meshes)
TCP_IN_EE = np.array([0.1475, 0.0018, 0.0], dtype=np.float64)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tmat(p, R=None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = p
    return T


RX_PI = np.diag([1.0, -1.0, -1.0])

# Fixed parent->joint transforms before each joint's own rotation
_PRE = [
    _tmat([0.0, 0.0, 0.0605]),
    _tmat([0.02, 0.0, 0.04]),
    _tmat([-0.264, 0.0, 0.0], RX_PI),
    _tmat([0.245, 0.0, -0.056]),
    _tmat([0.06775, 0.0005, -0.0865]),
    _tmat([0.02895, 0.0, 0.0865], RX_PI),
]
_AXES = ['Z', 'Y', 'Y', 'Y', 'Z', 'X']


def _rot_axis(axis: str, q: float) -> np.ndarray:
    if axis == 'X':
        return _rot_x(q)
    if axis == 'Y':
        return _rot_y(q)
    return _rot_z(q)


class ArxX5Kinematics:
    """FK/IK in world coordinates for an ARX X5 mounted at (base_pos, base_yaw_rad)."""

    def __init__(self, base_pos_m=(0.0, 0.0, 0.0), base_yaw_deg: float = 90.0, tcp_in_ee=TCP_IN_EE):
        self.base_pos = np.asarray(base_pos_m, dtype=np.float64)
        self.base_yaw = math.radians(base_yaw_deg)
        self.T_world_base = _tmat(self.base_pos, _rot_z(self.base_yaw))
        self.T_ee_tcp = _tmat(tcp_in_ee)

    def fk_all(self, q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        """Return (list of 6 link frames in world, T_world_ee, T_world_tcp)."""
        T = self.T_world_base.copy()
        frames = []
        for i in range(6):
            T = T @ _PRE[i]
            R_j = _rot_axis(_AXES[i], float(q[i]))
            T = T @ _tmat([0.0, 0.0, 0.0], R_j)
            frames.append(T.copy())
        T_ee = frames[-1]
        T_tcp = T_ee @ self.T_ee_tcp
        return frames, T_ee, T_tcp

    def fk_tcp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, T_tcp = self.fk_all(q)
        return T_tcp[:3, 3].copy(), T_tcp[:3, :3].copy()

    def jacobian_tcp(self, q: np.ndarray) -> np.ndarray:
        """Geometric 6x6 Jacobian [linear_vel; angular_vel] at TCP in world frame."""
        frames, _, T_tcp = self.fk_all(q)
        p_tcp = T_tcp[:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        ax_vec = {'X': np.array([1.0, 0.0, 0.0]), 'Y': np.array([0.0, 1.0, 0.0]), 'Z': np.array([0.0, 0.0, 1.0])}
        for i in range(6):
            # Joint i origin and axis in world frame (same before & after rotation around that axis)
            p_i = frames[i][:3, 3]
            z_i = frames[i][:3, :3] @ ax_vec[_AXES[i]]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return J

    @staticmethod
    def _rot_err(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
        Re = R_target @ R_curr.T
        tr = float(np.clip((np.trace(Re) - 1.0) * 0.5, -1.0, 1.0))
        ang = math.acos(tr)
        if ang < 1e-7:
            return 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
        return (ang / (2.0 * math.sin(ang))) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray | None = None,
        max_iter: int = 160,
        pos_tol: float = 2e-4,
        rot_tol: float = 2e-3,
        rot_weight: float = 0.35,
    ) -> tuple[np.ndarray, float, float]:
        """Damped least-squares IK with optional multi-seed fallback."""
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = np.asarray(target_rot, dtype=np.float64)
        lo = JOINT_LIMITS_RAD[:, 0]
        hi = JOINT_LIMITS_RAD[:, 1]

        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=np.float64).copy())
        # Compute analytical yaw toward target for robust backup seeds
        dp_base = self.T_world_base[:3, :3].T @ (target_pos - self.base_pos)
        yaw0 = math.atan2(dp_base[1], dp_base[0])
        for j2, j3, j4 in [(1.05, 1.45, -0.65), (1.35, 1.70, -0.90), (0.75, 1.10, -0.35), (1.60, 1.40, -1.10)]:
            seeds.append(np.clip([yaw0, j2, j3, j4, 0.0, 0.0], lo, hi))

        best_q, best_pe, best_re = None, 1e9, 1e9
        for s_idx, q0 in enumerate(seeds):
            q = np.clip(q0.copy(), lo, hi)
            for _ in range(max_iter):
                p, R = self.fk_tcp(q)
                ep = target_pos - p
                er = self._rot_err(target_rot, R)
                pe = float(np.linalg.norm(ep))
                re = float(np.linalg.norm(er))
                if pe < pos_tol and re < rot_tol:
                    return q, pe, re
                J = self.jacobian_tcp(q)
                W = np.diag([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])
                Jw = W @ J
                ew = W @ np.concatenate([ep, er])
                lam = 0.015 if pe > 0.03 else 0.004
                dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + (lam ** 2) * np.eye(6), ew)
                step_scale = min(1.0, 0.25 / (float(np.linalg.norm(dq)) + 1e-9))
                q = np.clip(q + step_scale * dq, lo, hi)
            p, R = self.fk_tcp(q)
            pe = float(np.linalg.norm(target_pos - p))
            re = float(np.linalg.norm(self._rot_err(target_rot, R)))
            if pe + 0.1 * re < best_pe + 0.1 * best_re:
                best_q, best_pe, best_re = q.copy(), pe, re
            # If user supplied q_init and it converged well, keep continuity!
            if s_idx == 0 and best_pe < 1e-3 and best_re < 1e-2:
                return best_q, best_pe, best_re
        return best_q, best_pe, best_re


def rot_top_down_jaw_along_x() -> np.ndarray:
    """Gripper +X pointing straight DOWN (-Z), jaw opening +Y along world +X (straddling frame handle!)."""
    # ee +X -> world -Z, ee +Y -> world +X, ee +Z = X x Y -> (-Z) x (+X) = -Y
    return np.column_stack([
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
    ])


def rot_top_down_jaw_along_y() -> np.ndarray:
    """Gripper +X pointing straight DOWN (-Z), jaw opening +Y along world +Y (straddling marker tab!)."""
    # ee +X -> world -Z, ee +Y -> world +Y, ee +Z = (-Z) x (+Y) = +X
    return np.column_stack([
        np.array([0.0, 0.0, -1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ])


def rot_angled_push_marker(pitch_deg: float = 55.0) -> np.ndarray:
    """Gripper approaching marker tab from -X/above, jaws straddling Y thickness of marker tab."""
    p = math.radians(pitch_deg)
    # ee +X points along (+cos(p), 0, -sin(p)) -> forward toward +X and down -Z
    x_ax = np.array([math.cos(p), 0.0, -math.sin(p)])
    y_ax = np.array([0.0, 1.0, 0.0])  # jaw closing along Y!
    z_ax = np.cross(x_ax, y_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


if __name__ == '__main__':
    # Quick reachability audit for proposed lab_030 A-03 optical table layout!
    # Bench origin: (1.40, 0.30, 0.925), Rack center: (1.56, 0.12, 0.925), ARX X5 base: (1.76, -0.04, 0.925), yaw=90°
    bench = np.array([1.40, 0.30, 0.925])
    rack = np.array([1.56, 0.12, 0.925])
    for rx, ry in [(1.74, -0.06), (1.76, -0.04), (1.72, -0.08)]:
        kin = ArxX5Kinematics(base_pos_m=(rx, ry, 0.925), base_yaw_deg=90.0)
        targets = [
            ('RackEmpty_Grasp', rack + [-0.029, 0.0, 0.078], rot_top_down_jaw_along_x()),
            ('RackEmpty_Lift',  rack + [-0.029, 0.0, 0.160], rot_top_down_jaw_along_x()),
            ('RackRed_Grasp',   rack + [+0.029, 0.0, 0.078], rot_top_down_jaw_along_x()),
            ('Slot_Above',      bench + [0.255, 0.0, 0.250], rot_top_down_jaw_along_x()),
            ('Slot_Seated',     bench + [0.255, 0.0, 0.186], rot_top_down_jaw_along_x()),
            ('Marker_Start',    bench + [0.543, -0.025, 0.066], rot_angled_push_marker(55.0)),
            ('Marker_RedEnd',   bench + [0.543, -0.1145, 0.066], rot_angled_push_marker(55.0)),
            ('Marker_TopStart', bench + [0.543, -0.025, 0.068], rot_top_down_jaw_along_y()),
            ('Marker_TopRed',   bench + [0.543, -0.1145, 0.068], rot_top_down_jaw_along_y()),
        ]
        print(f'=== Robot base=({rx:.2f}, {ry:.2f}, 0.925) ===')
        ok = True
        for name, pos, R in targets:
            q, pe, re = kin.solve_ik(pos, R)
            print(f'  {name:16s} pe={pe*1000:5.2f}mm re={math.degrees(re):5.2f}deg q_deg={np.round(np.degrees(q), 1).tolist()}')
            if pe > 0.002 or re > 0.02:
                ok = False
        print('  ALL_OK:', ok)
