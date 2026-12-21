"""Exact USD-derived 6-DOF FK and damped-LS / Newton-Raphson IK for UR5e + Robotiq 2F-85."""
from __future__ import annotations

import math
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def _to_mat4(pos, rotq) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    q = Gf.Quatd(rotq)
    w = q.GetReal()
    x, y, z = q.GetImaginary()
    m[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    m[:3, 3] = [float(pos[0]), float(pos[1]), float(pos[2])]
    return m


def _rot_axis_mat4(axis: str, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float64)
    if axis == "X":
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    elif axis == "Y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def _gf_mat_to_col4(gf_mat: Gf.Matrix4d) -> np.ndarray:
    return np.array([[gf_mat[r][c] for c in range(4)] for r in range(4)], dtype=np.float64).T


class UR5eRobotiqIK:
    """Exact kinematic chain built directly from composed USD joint transforms in initial_scene.usdc."""

    def __init__(self, stage: Usd.Stage, robot_root: str = "/World/UR5eRobot"):
        self.stage = stage
        self.robot_root = robot_root
        xc = UsdGeom.XformCache()
        base_prim = stage.GetPrimAtPath(f"{robot_root}/base_link")
        if not base_prim:
            raise RuntimeError(f"Missing UR5e base_link at {robot_root}/base_link")
        self.T_world_base = _gf_mat_to_col4(xc.GetLocalToWorldTransform(base_prim))

        self.chain = []
        self.lower_rad = []
        self.upper_rad = []
        for jname in (*JOINT_NAMES, "robot_gripper_joint"):
            jp = stage.GetPrimAtPath(f"{robot_root}/joints/{jname}")
            if not jp:
                raise RuntimeError(f"Missing joint {robot_root}/joints/{jname}")
            is_rev = jp.IsA(UsdPhysics.RevoluteJoint)
            j = UsdPhysics.RevoluteJoint(jp) if is_rev else UsdPhysics.Joint(jp)
            axis = j.GetAxisAttr().Get() if is_rev else None
            M0 = _to_mat4(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
            M1_inv = np.linalg.inv(_to_mat4(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()))
            self.chain.append((jname, axis, M0, M1_inv))
            if is_rev:
                lo = j.GetLowerLimitAttr().Get()
                hi = j.GetUpperLimitAttr().Get()
                self.lower_rad.append(math.radians(float(lo if lo is not None else -360.0)))
                self.upper_rad.append(math.radians(float(hi if hi is not None else 360.0)))
        self.lower_rad = np.array(self.lower_rad, dtype=np.float64)
        self.upper_rad = np.array(self.upper_rad, dtype=np.float64)

    def fk_links(self, q_rad: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        T = self.T_world_base.copy()
        pts = {}
        for i, (jname, axis, M0, M1_inv) in enumerate(self.chain):
            if axis is not None:
                T = T @ M0 @ _rot_axis_mat4(axis, float(q_rad[i])) @ M1_inv
            else:
                T = T @ M0 @ M1_inv
            pts[jname] = T[:3, 3].copy()
        return T, pts

    def fk_tool(self, q_rad: np.ndarray, tool_offset_local=(0.0, 0.0, 0.1337)) -> tuple[np.ndarray, np.ndarray]:
        T, _ = self.fk_links(q_rad)
        off = np.asarray(tool_offset_local, dtype=np.float64)
        return T[:3, 3] + T[:3, :3] @ off, T[:3, :3].copy()

    def _solve_from_seed(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        seed_rad: np.ndarray,
        tool_offset_local,
        max_iter: int = 70,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> tuple[np.ndarray, float, float]:
        q = np.asarray(seed_rad, dtype=np.float64).copy()
        eps = 1e-5
        lam = 1e-3
        for _ in range(max_iter):
            p, R = self.fk_tool(q, tool_offset_local)
            ep = target_pos - p
            er = Rotation.from_matrix(target_R @ R.T).as_rotvec()
            p_err = float(np.linalg.norm(ep))
            r_err = float(np.linalg.norm(er))
            if p_err <= pos_tol and r_err <= rot_tol:
                return q, p_err, r_err
            J = np.empty((6, 6), dtype=np.float64)
            for j in range(6):
                qp = q.copy()
                qp[j] += eps
                pp, Rp = self.fk_tool(qp, tool_offset_local)
                J[:3, j] = (pp - p) / eps
                J[3:, j] = Rotation.from_matrix(Rp @ R.T).as_rotvec() / eps
            err = np.concatenate([ep, er])
            dq = np.linalg.solve(J.T @ J + (lam * lam) * np.eye(6), J.T @ err)
            ms = float(np.max(np.abs(dq)))
            if ms > 0.35:
                dq *= 0.35 / ms
            q_next = np.clip(q + dq, self.lower_rad + 1e-3, self.upper_rad - 1e-3)
            pn, Rn = self.fk_tool(q_next, tool_offset_local)
            c_old = p_err * p_err + 0.25 * r_err * r_err
            ep_n = target_pos - pn
            er_n = Rotation.from_matrix(target_R @ Rn.T).as_rotvec()
            c_new = float(np.dot(ep_n, ep_n) + 0.25 * np.dot(er_n, er_n))
            if c_new < c_old:
                q = q_next
                lam = max(1e-5, lam * 0.6)
            else:
                lam = min(0.5, lam * 2.5)
        p, R = self.fk_tool(q, tool_offset_local)
        return q, float(np.linalg.norm(target_pos - p)), float(np.linalg.norm(Rotation.from_matrix(target_R @ R.T).as_rotvec()))

    def solve(
        self,
        target_pos,
        target_R: np.ndarray,
        seed_deg,
        tool_offset_local=(0.0, 0.0, 0.1337),
        pos_tol: float = 2.5e-4,
        rot_tol: float = 2.5e-3,
        min_elbow_z: float = 1.06,
        min_w1_z: float = 0.98,
        min_w2_z: float = 0.96,
    ) -> np.ndarray:
        """Solve 6-DOF UR5e IK returning clean elbow-up joint angles in DEGREES closest to seed_deg."""
        tp = np.asarray(target_pos, dtype=np.float64).reshape(3)
        tR = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
        seed_rad = np.deg2rad(np.asarray(seed_deg, dtype=np.float64).reshape(6))

        # Fast path: direct local continuation from seed_deg
        q0, pe0, re0 = self._solve_from_seed(tp, tR, seed_rad, tool_offset_local, max_iter=60)
        if pe0 <= pos_tol and re0 <= rot_tol:
            q0u = self._unwrap_near(q0, seed_rad)
            _, pts = self.fk_links(q0u)
            if (
                pts["elbow_joint"][2] >= min_elbow_z
                and pts["wrist_1_joint"][2] >= min_w1_z
                and pts["wrist_2_joint"][2] >= min_w2_z
                and float(np.max(np.abs(q0u - seed_rad))) < math.radians(75.0)
            ):
                return np.rad2deg(q0u)

        # Multi-seed elbow-up fallback covering both vertical (w2=-90) and horizontal (w2=+65/-65) wrist branches
        candidates = [seed_rad]
        for pan in (-55, -25, 0, 20):
            for sl, el in ((-105, 105), (-85, 120), (-70, 100), (-115, 130)):
                for w1 in (-135, -85, -55):
                    for w2 in (-80, 65):
                        candidates.append(np.deg2rad([pan, sl, el, w1, w2, -45.0]))

        best_q = None
        best_cost = 1e18
        for s in candidates:
            q, pe, re = self._solve_from_seed(tp, tR, s, tool_offset_local, max_iter=60)
            if pe > pos_tol or re > rot_tol:
                continue
            qu = self._unwrap_near(q, seed_rad)
            _, pts = self.fk_links(qu)
            if (
                pts["elbow_joint"][2] < min_elbow_z
                or pts["wrist_1_joint"][2] < min_w1_z
                or pts["wrist_2_joint"][2] < min_w2_z
            ):
                continue
            cost = float(np.linalg.norm((qu - seed_rad) * np.array([1.2, 1.5, 1.5, 1.0, 1.0, 0.4])))
            if cost < best_cost:
                best_cost = cost
                best_q = qu

        if best_q is None:
            raise RuntimeError(f"UR5e IK failed for pos={tp.tolist()} seed={np.round(seed_deg, 1).tolist()}")
        return np.rad2deg(best_q)

    def _unwrap_near(self, q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        qu = q.copy()
        for j in range(6):
            while qu[j] - ref[j] > math.pi and (qu[j] - 2 * math.pi) >= self.lower_rad[j]:
                qu[j] -= 2 * math.pi
            while qu[j] - ref[j] < -math.pi and (qu[j] + 2 * math.pi) <= self.upper_rad[j]:
                qu[j] += 2 * math.pi
        return qu


def make_tool_rotation(tool_z_world, tool_y_hint) -> np.ndarray:
    """Orthonormal 3x3 rotation R=[x,y,z] for Robotiq base_link (+Z fingers, +Y opening, -X camera)."""
    z = np.asarray(tool_z_world, dtype=np.float64)
    z /= np.linalg.norm(z)
    yh = np.asarray(tool_y_hint, dtype=np.float64)
    y = yh - np.dot(yh, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, y, z])
