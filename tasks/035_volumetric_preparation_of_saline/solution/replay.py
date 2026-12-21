"""Replay native targets and metered operations through the same API as the Agent."""

from pathlib import Path

import numpy as np

from simbench.client import RobotClient


def main():
    robot = RobotClient(use_proxy=False, timeout=600)
    spec = robot.spec()
    if spec["task_id"] != "volumetric_saline_100ml" or spec["physics_hz"] != 240:
        raise RuntimeError("Unexpected frozen workcell")
    with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
        names = archive["joint_names"].tolist()
        ticks, q = archive["steps"], archive["positions_rad"]
        if (len(set(names)) != 27 or set(names) != set(spec["joint_limits_rad"])
                or q.shape != (len(ticks), len(names)) or not np.isfinite(q).all() or np.any(ticks != 1)):
            raise ValueError("Invalid recorded targets")
        ops = {int(i): {"operation": op, "volume_ml": volume}
               for i, op, volume in zip(archive["tool_rows"].tolist(), archive["tool_operations"].tolist(),
                                        archive["tool_volumes_ml"].tolist(), strict=True)}
        limits = np.asarray([spec["joint_limits_rad"][name] for name in names])
        q_safe = np.clip(q, limits[:, 0], limits[:, 1])
        if (max_error := np.max(np.abs(q_safe - q))) > 1e-5:
            raise ValueError(f"Reference target is {max_error} radians outside the native limits")
        count = 0
        for start in range(0, len(ticks), 24):
            batch = []
            for i in range(start, min(start + 24, len(ticks))):
                row = {"type": "joint_position", "steps": 1,
                       "positions_rad": dict(zip(names, q_safe[i].tolist(), strict=True))}
                if i in ops:
                    row["tool_control"] = ops[i]
                batch.append(row)
            result = robot.submit(batch)
            count += len(batch)
            if result["executed_steps"] != count or result["executed_rows"] != len(batch):
                raise RuntimeError(f"Reference stopped at {result['executed_steps']} of {count} ticks")
            if count % 2400 < len(batch):
                print(f"{count}/{len(ticks)} physics ticks", flush=True)
    print(f"Completed {count} physics ticks", flush=True)


if __name__ == "__main__":
    main()
