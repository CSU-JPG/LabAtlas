"""Replay the captured actuator command archive via the public robot API."""

from pathlib import Path

import numpy as np

from simbench.client import RobotClient


def main():
    robot = RobotClient(use_proxy=False, timeout=600)
    spec = robot.spec()
    with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
        if archive["task_id"].item() != spec["task_id"] or archive["physics_hz"].item() != spec["physics_hz"]:
            raise ValueError("The control archive belongs to a different workcell")
        names = archive["joint_names"].tolist()
        positions = archive["positions_rad"]
        is_position = archive["is_position"]
        if len(names) != len(set(names)) or set(names) != set(spec["joint_limits_rad"]):
            raise ValueError("The recorded actuator list differs from the workcell")
        limits = spec["joint_limits_rad"]
        clipped = np.clip(positions, [limits[n][0] for n in names], [limits[n][1] for n in names])
        if np.nanmax(np.abs(clipped - positions)) > 1e-5:
            raise ValueError("A recorded position is outside the native limits")
        fields = [("positions_rad", names, clipped)]
        for key in ("velocity_rad_s","grippers_m","gripper_velocity_m_s"):
            if key in archive:
                labels = names if key == "velocity_rad_s" else archive["grippers"].tolist()
                bound = spec["joint_velocity_limits_rad_s"] if key == "velocity_rad_s" else (
                    spec["gripper_velocity_limits_m_s"] if key == "gripper_velocity_m_s" else spec["gripper_limits_m"])
                raw = archive[key]
                values = raw.copy()
                for i, label in enumerate(labels):
                    lo, hi = bound[label] if key == "grippers_m" else (-bound[label], bound[label])
                    values[:,i] = np.clip(raw[:,i], lo, hi)
                if np.isinf(raw).any() or np.nanmax(np.abs(values - raw)) > 1e-5:
                    raise ValueError("A recorded drive value is outside the native limits")
                fields.append((key, labels, values))
        count = len(is_position)
        if any(x.shape[:2] != (count, len(keys)) or (x.ndim != 2 and
               (not key.startswith("gripper") or x.shape[2:] != (2,))) for key, keys, x in fields):
            raise ValueError("Invalid recorded action matrix")
        efforts = archive["gripper_effort_n"]
        sides = archive["grippers"].tolist()
        effort_limits = spec["actions"]["joint_position"]["gripper_effort_n"]
        if (efforts.shape != (count, len(sides)) or not np.isfinite(efforts).all() or
                any(np.any(efforts[:, i] < effort_limits[s][0]) or
                    np.any(efforts[:, i] > effort_limits[s][1]) for i, s in enumerate(sides))):
            raise ValueError("Invalid recorded gripper effort")
        previous_effort = np.zeros(len(sides))
        for start in range(0, count, 24):
            batch = []
            for i in range(start, min(start+24,count)):
                action = {"type": "joint_position" if is_position[i] else "wait", "steps": 1}
                if is_position[i]:
                    for key, labels, values in fields:
                        selected = {name: val.tolist() for name,val in zip(labels,values[i],strict=True)
                                    if np.isfinite(val).all()}
                        if selected:
                            action[key] = selected
                    changed = {side: float(value) for side, value, previous in
                               zip(sides, efforts[i], previous_effort) if value != previous}
                    if changed:
                        action["gripper_effort_n"] = changed
                    previous_effort = efforts[i]
                batch.append(action)
            result = robot.submit(batch)
            if result["executed_rows"] != len(batch) or result["executed_steps"] != start+len(batch):
                raise RuntimeError(f"Reference replay stopped at tick {result['executed_steps']}")
            if (start+len(batch))%2400 < len(batch):
                print(f"{start+len(batch)}/{count}", flush=True)
        print(f"Completed {count} native physics ticks", flush=True)


if __name__ == "__main__":
    main()

