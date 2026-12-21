"""Task-only official Lula IK for each Panda chain of the assembled dual-arm robot."""

import numpy as np
from pxr import UsdGeom

from pathlib import Path


def _quaternion(rotation):
    q = rotation.ExtractRotationQuat()
    return np.array([q.GetReal(), *q.GetImaginary()], dtype=np.float64)


def _rotation_error(a, b):
    return float(np.arccos(np.clip((np.trace(a.T @ b) - 1) * 0.5, -1, 1)))


def _matrix(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class DualArmIK:
    """Official Franka Lula kinematics in world coordinates (wxyz quats)."""

    def __init__(self, stage, metadata):
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate(
            "isaacsim.robot_motion.motion_generation", True
        )
        import lula
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

        kin = Path(__file__).resolve().parents[1] / "kinematics"
        config = {
            "robot_description_path": str(kin / "robot_descriptor.yaml"),
            "urdf_path": str(kin / "franka_kinematics.urdf"),
        }
        self.stage, self.metadata = stage, metadata
        self.solvers, self.limits, self.base_poses, self.last_result = {}, {}, {}, {}
        for side in ("left", "right"):
            solver = LulaKinematicsSolver(**config)
            assert solver.get_joint_names() == [f"panda_joint{i}" for i in range(1, 8)]
            assert "panda_hand" in solver.get_all_frame_names()
            solver.max_num_descents = 32
            solver.ccd_max_iterations = 80
            solver.bfgs_max_iterations = 150
            solver.bfgs_cspace_limit_biasing = (
                lula.CyclicCoordDescentIkConfig.CSpaceLimitBiasing.ENABLE
            )
            solver.sampling_seed = 1729
            lower, upper = solver.get_cspace_position_limits()
            arm = metadata["arms"][side]
            ordered = [p for _, p in sorted(arm["joint_paths"].items(), key=lambda x: int(x[0]))]
            usd_limits = np.array([
                [
                    np.deg2rad(stage.GetPrimAtPath(p).GetAttribute("physics:lowerLimit").Get()),
                    np.deg2rad(stage.GetPrimAtPath(p).GetAttribute("physics:upperLimit").Get()),
                ]
                for p in ordered
            ])
            self.solvers[side] = solver
            self.limits[side] = (
                np.maximum(lower, usd_limits[:, 0]),
                np.minimum(upper, usd_limits[:, 1]),
            )
        self.refresh_bases()

    def refresh_bases(self):
        cache = UsdGeom.XformCache()
        for side, solver in self.solvers.items():
            base_path = self.metadata["arms"][side]["base"]
            matrix = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(base_path))
            position, quaternion = np.array(matrix.ExtractTranslation()), _quaternion(matrix)
            solver.set_robot_base_pose(position, quaternion)
            self.base_poses[side] = {
                "path": base_path,
                "position": position.tolist(),
                "quaternion_wxyz": quaternion.tolist(),
            }

    def forward(self, side, joint_positions):
        return self.solvers[side].compute_forward_kinematics(
            "panda_hand", np.asarray(joint_positions, dtype=float)
        )

    def solve(self, side, target_position, target_quaternion_wxyz, warm_start, attempts=5):
        solver = self.solvers[side]
        target_position = np.asarray(target_position, dtype=float)
        target_quat = np.asarray(target_quaternion_wxyz, dtype=float)
        target_rot = _matrix(target_quat)
        warm = np.asarray(warm_start, dtype=float)
        lo, hi = self.limits[side]

        best = None
        for attempt in range(attempts):
            seed = warm if attempt == 0 else np.clip(
                warm + np.random.default_rng(100 + attempt).normal(0.0, 0.25, size=7),
                lo + 0.02, hi - 0.02,
            )
            q, ok = solver.compute_inverse_kinematics(
                "panda_hand", target_position, target_quat, warm_start=seed
            )
            q = np.asarray(q, dtype=float)
            pos, rot = self.forward(side, q)
            pos_err = float(np.linalg.norm(pos - target_position))
            rot_err = _rotation_error(rot, target_rot)
            in_bounds = bool(np.all(q >= lo - 1e-4) and np.all(q <= hi + 1e-4))
            score = pos_err + 0.1 * rot_err
            if ok and in_bounds and pos_err < 1.5e-3 and rot_err < 0.02:
                self.last_result[side] = {
                    "ok": True, "pos_err": pos_err, "rot_err": rot_err
                }
                return q, True
            if best is None or score < best[0]:
                best = (score, q, pos_err, rot_err, ok and in_bounds)
        _, q, pos_err, rot_err, valid = best
        self.last_result[side] = {
            "ok": valid and pos_err < 3e-3 and rot_err < 0.04,
            "pos_err": pos_err,
            "rot_err": rot_err,
        }
        return q, self.last_result[side]["ok"]
