"""Task-only official Lula IK for each Panda chain of the assembled dual-arm robot.

Returns joint solutions only. Interpolated trajectories and contact/collision acceptance
remain with the task controller; Lula IK itself has no obstacle avoidance.
"""

import numpy as np
from pxr import UsdGeom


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
    """Use the installed official Franka model, in world coordinates, with wxyz quats."""

    def __init__(self, stage, metadata):
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate(
            "isaacsim.robot_motion.motion_generation", True
        )
        import lula
        from isaacsim.robot_motion.motion_generation import (
            LulaKinematicsSolver,
        )

        from .scene import DIRECTORY
        kinematics = DIRECTORY.parent / "kinematics"
        config = dict(
            urdf_path=str(kinematics / "lula_franka_gen.urdf"),
            robot_description_path=str(kinematics / "robot_descriptor.yaml"),
        )
        self.stage, self.metadata = stage, metadata
        self.config = config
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
            ordered_paths = [
                path
                for _, path in sorted(
                    arm["joint_paths"].items(), key=lambda item: int(item[0])
                )
            ]
            usd_limits = np.array(
                [
                    [
                        np.deg2rad(
                            stage.GetPrimAtPath(path)
                            .GetAttribute("physics:lowerLimit")
                            .Get()
                        ),
                        np.deg2rad(
                            stage.GetPrimAtPath(path)
                            .GetAttribute("physics:upperLimit")
                            .Get()
                        ),
                    ]
                    for path in ordered_paths
                ]
            )
            self.solvers[side] = solver
            self.limits[side] = (
                np.maximum(lower, usd_limits[:, 0]),
                np.minimum(upper, usd_limits[:, 1]),
            )

        self.refresh_bases()

    def refresh_bases(self):
        """Read the complete composed mount transform; never assume translation-only bases."""
        cache = UsdGeom.XformCache()
        for side, solver in self.solvers.items():
            base_path = self.metadata["arms"][side]["base"]
            matrix = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(base_path))
            position, quaternion = (
                np.array(matrix.ExtractTranslation()),
                _quaternion(matrix),
            )
            solver.set_robot_base_pose(position, quaternion)
            self.base_poses[side] = {
                "path": base_path,
                "position": position.tolist(),
                "quaternion_wxyz": quaternion.tolist(),
            }

    def forward(self, side, joint_positions):
        """World panda_hand position and column-vector 3x3 rotation."""
        return self.solvers[side].compute_forward_kinematics(
            "panda_hand", np.asarray(joint_positions, dtype=float)
        )

    def solve(
        self,
        side,
        target_position,
        target_orientation,
        warm_start,
        *,
        position_tolerance=0.0002,
        orientation_tolerance=0.002,
        attempts=5,
    ):
        """Return (seven joint positions in Panda order, success), without moving the robot.

        The actual current q is tried first. Bounded alternate seeds let Lula leave the
        joint-5-limited local branch. Successful solutions are ranked for proximity and
        distance from limits; FK is checked independently against the requested world pose.
        """
        solver = self.solvers[side]
        target_position = np.asarray(target_position, dtype=np.float64).reshape(3)
        target_orientation = np.asarray(target_orientation, dtype=np.float64).reshape(4)
        target_orientation /= np.linalg.norm(target_orientation)
        warm = np.asarray(warm_start, dtype=np.float64).reshape(7)
        lower, upper = self.limits[side]

        seeds = [
            warm,
            [0, -0.4, 0, -1.8, 0, 1.4, 0.785398],
            [0, -0.8, -0.8, -1.9, -1.4, 1.7, 0.5],
            [0, -0.8, 0.8, -1.9, 1.4, 1.7, 0.5],
            [0.5, -0.8, -0.5, -2.2, -1.0, 2.0, -0.5],
        ]

        desired_rotation = _matrix(target_orientation)
        candidates, failures = [], []

        for index, seed in enumerate(seeds[:attempts]):
            seed = np.clip(np.asarray(seed, dtype=float), lower + 1e-4, upper - 1e-4)
            solver.sampling_seed = 1729 + index
            q, success = solver.compute_inverse_kinematics(
                "panda_hand",
                target_position,
                target_orientation,
                warm_start=seed,
                position_tolerance=position_tolerance * 0.25,
                orientation_tolerance=orientation_tolerance * 0.25,
            )
            q = np.array(q, dtype=float, copy=True)
            if (
                q.shape != (7,)
                or not np.all(np.isfinite(q))
                or np.any(q < lower - 1e-6)
                or np.any(q > upper + 1e-6)
            ):
                failures.append(
                    {
                        "seed_index": index,
                        "q": q.tolist(),
                        "lula_success": bool(success),
                        "reason": "solver returned invalid joint vector",
                    }
                )
                continue
            p, r = self.forward(side, q)
            p_error, r_error = (
                float(np.linalg.norm(np.asarray(p).reshape(3) - target_position)),
                _rotation_error(r, desired_rotation),
            )
            margin = float(np.min(np.minimum(q - lower, upper - q)))
            info = {
                "seed_index": index,
                "position_error_m": p_error,
                "orientation_error_rad": r_error,
                "min_joint_limit_margin_rad": margin,
                "q": q.tolist(),
                "lula_success": bool(success),
            }
            valid = (
                np.all(np.isfinite(q))
                and margin > 1e-5
                and p_error <= position_tolerance
                and r_error <= orientation_tolerance
            )
            if valid:
                score = float(np.linalg.norm(q - warm) + 2.0 * max(0, 0.12 - margin))
                candidates.append((score, q, info))
            else:
                failures.append(info)

        if candidates:
            _, q, info = min(candidates, key=lambda value: value[0])
            info.update(
                success=True,
                successful_candidates=len(candidates),
                base_pose=self.base_poses[side],
            )
            self.last_result[side] = info
            return q, True

        self.last_result[side] = {
            "success": False,
            "failures": failures,
            "base_pose": self.base_poses[side],
        }
        return warm.copy(), False
