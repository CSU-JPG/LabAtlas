"""Stream measured robot states from the trusted simulator."""
import json
import logging
import os


FILENAME = "trajectory.jsonl"
ARCHIVE_FILENAME = "trajectory.npz"


class TrajectoryRecorder:
    def __init__(self, path, physics_hz):
        self.path = path
        self.physics_hz = physics_hz
        self.stream = path.open("x", encoding="utf-8")
        self.last = None
        self.samples = 0
        self.failed = False
        self.joint_names = set()
        self.arm_names = set()
        self.gripper_names = set()

    def write(self, observation, episode, tick, episode_steps):
        proprio = observation.get("proprio", {})
        poses = observation.get("tcp_poses", {})
        openings = proprio.get("gripper_openings_m", {})
        if not poses and "tcp_pose" in observation:
            poses = {"tool": observation["tcp_pose"]}
        if not openings and "gripper_opening" in proprio:
            openings = {"tool": proprio["gripper_opening"]}
        row = {
            "episode": episode,
            "physics_steps": tick,
            "episode_steps": episode_steps,
            "sim_time_s": episode_steps / self.physics_hz,
            "trial_sim_time_s": tick / self.physics_hz,
            "joint_positions_rad": proprio.get("joint_pos", {}),
            "joint_velocities_rad_s": proprio.get("joint_vel", {}),
            "tcp_poses": poses,
            "gripper_openings_m": openings,
        }
        self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.joint_names.update(row["joint_positions_rad"], row["joint_velocities_rad_s"])
        self.arm_names.update(poses)
        self.gripper_names.update(openings)
        self.last = (episode, tick)
        self.samples += 1

    def fail(self):
        self.failed = True
        logging.getLogger(__name__).exception("Trusted trajectory recording failed")

    def close(self):
        try:
            self.stream.close()
        except OSError:
            self.fail()

    def save_archive(self):
        import numpy as np

        joints, arms, grippers = map(sorted, (self.joint_names, self.arm_names, self.gripper_names))
        n = self.samples
        clock = {field: np.empty(n, dtype=np.int64) for field in ("episode", "physics_steps", "episode_steps")}
        clock.update((field, np.empty(n, dtype=np.float64)) for field in ("sim_time_s", "trial_sim_time_s"))
        positions = np.empty((n, len(joints)), dtype=np.float64)
        velocities = np.empty_like(positions)
        tcp_positions = np.full((n, len(arms), 3), np.nan, dtype=np.float64)
        tcp_quaternions = np.full((n, len(arms), 4), np.nan, dtype=np.float64)
        openings = np.empty((n, len(grippers)), dtype=np.float64)
        count = 0
        with self.path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                for name, values in clock.items():
                    values[i] = row[name]
                positions[i] = [row["joint_positions_rad"].get(name, np.nan) for name in joints]
                velocities[i] = [row["joint_velocities_rad_s"].get(name, np.nan) for name in joints]
                for j, name in enumerate(arms):
                    pose = row["tcp_poses"].get(name)
                    if pose is not None:
                        tcp_positions[i, j] = pose["position_m"]
                        tcp_quaternions[i, j] = pose["quaternion_wxyz"]
                openings[i] = [row["gripper_openings_m"].get(name, np.nan) for name in grippers]
                count += 1
        if count != n:
            raise ValueError("Trajectory sample count changed before compression")

        path = self.path.with_name(ARCHIVE_FILENAME)
        temporary = path.with_name("." + path.name + ".writing")
        with temporary.open("xb") as output:
            try:
                np.savez_compressed(output, **clock, joint_names=np.array(joints, dtype=str),
                                    arm_names=np.array(arms, dtype=str), gripper_names=np.array(grippers, dtype=str),
                                    joint_positions_rad=positions, joint_velocities_rad_s=velocities,
                                    tcp_position_m=tcp_positions, tcp_quaternion_wxyz=tcp_quaternions,
                                    gripper_openings_m=openings,
                                    sample_hz=self.physics_hz, physics_hz=self.physics_hz)
                output.flush()
                os.link(temporary, path)
            finally:
                temporary.unlink()

    def finish(self, *, backend_failed):
        self.close()
        archive = None
        if self.samples:
            try:
                self.save_archive()
                archive = ARCHIVE_FILENAME
            except (ImportError, OSError, ValueError, TypeError, KeyError, IndexError):
                self.fail()
        return {"artifact": archive, "raw_artifact": FILENAME,
                "status": "incomplete" if self.failed or backend_failed else "saved",
                "samples": self.samples, "sample_hz": self.physics_hz, "physics_hz": self.physics_hz}
