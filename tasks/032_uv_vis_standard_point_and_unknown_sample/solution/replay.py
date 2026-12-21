"""Replay recorded robot targets through the published control API."""

from pathlib import Path

import numpy as np

from simbench.client import RobotClient


def bounded(values, bounds):
    result = np.clip(values, bounds[:, 0], bounds[:, 1])
    if np.max(np.abs(result - values)) > 1e-5:
        raise ValueError("Recorded target exceeds the native drive limits")
    return result


def main():
    robot = RobotClient(use_proxy=False, timeout=600)
    spec = robot.spec()
    if spec["task_id"] != "uvvis_standard_curve" or spec["physics_hz"] != 240:
        raise RuntimeError("Unexpected frozen workcell")
    with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
        names = archive["joint_names"].tolist()
        q, dq, ticks = archive["position"], archive["velocity"], archive["steps"]
        profiles = archive["drive_profile"]
        if (len(set(names)) != 18 or q.shape != (len(ticks), len(names)) or dq.shape != q.shape
                or np.any(ticks != 1) or not np.isfinite(q).all() or not np.isfinite(dq).all()
                or profiles.shape != ticks.shape):
            raise ValueError("Invalid expert control archive")
        arm_names = list(spec["joint_limits_rad"])
        arm = [names.index(n) for n in arm_names]
        pairs = {side: [names.index(f"{side}_panda_finger_joint{i}") for i in (1, 2)]
                 for side in spec["gripper_limits_m"]}
        arm_q = bounded(q[:, arm], np.array([spec["joint_limits_rad"][n] for n in arm_names]))
        speed = np.array([spec["joint_velocity_limits_rad_s"][n] for n in arm_names])
        arm_dq = bounded(dq[:, arm], np.column_stack((-speed, speed)))
        gripper_q = {side: bounded(q[:, inds], np.tile(spec["gripper_limits_m"][side], (2, 1)))
                     for side, inds in pairs.items()}
        gripper_dq = {side: bounded(dq[:, inds], np.tile(
            (-spec["gripper_velocity_limits_m_s"][side], spec["gripper_velocity_limits_m_s"][side]), (2, 1)))
                      for side, inds in pairs.items()}
        executed, profile = 0, None
        for start in range(0, len(ticks), 24):
            batch = []
            for i in range(start, min(start + 24, len(ticks))):
                action = {"type": "joint_position", "steps": int(ticks[i]),
                          "positions_rad": dict(zip(arm_names, arm_q[i].tolist(), strict=True)),
                          "velocity_rad_s": dict(zip(arm_names, arm_dq[i].tolist(), strict=True)),
                          "grippers_m": {side: values[i].tolist() for side, values in gripper_q.items()}}
                if any(np.any(x[i]) for x in gripper_dq.values()):
                    action["gripper_velocity_m_s"] = {side: values[i].tolist() for side, values in gripper_dq.items()}
                if profiles[i] != profile:
                    profile = str(profiles[i])
                    action["drive_profile"] = profile
                batch.append(action)
            result = robot.submit(batch)
            executed += len(batch)
            if result["executed_rows"] != len(batch) or result["executed_steps"] != executed:
                raise RuntimeError(f"Reference stopped at tick {result['executed_steps']} of {executed}")
            if executed % 2400 < len(batch):
                print(f"{executed}/{len(ticks)} physics ticks", flush=True)
    print(f"Completed {executed} physics ticks", flush=True)


if __name__ == "__main__":
    main()
