"""Replay exact native drive targets through the same interface used by the Agent."""

from pathlib import Path

import numpy as np

from simbench.client import RobotClient

TASK = "helmholtz_compass"


def main():
    robot = RobotClient(use_proxy=False, timeout=600)
    spec = robot.spec()
    if spec["task_id"] != TASK or spec["physics_hz"] != 240:
        raise RuntimeError("Unexpected frozen workcell")
    with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
        names = archive["joint_names"].tolist()
        q, ticks = archive["positions_rad"], archive["steps"]
        dq = archive["velocity_rad_s"] if "velocity_rad_s" in archive else None
        if (set(names) != set(spec["joint_limits_rad"]) or len(names) != len(set(names))
                or q.shape != (len(ticks), len(names)) or np.any(ticks != 1)
                or not np.isfinite(q).all()):
            raise ValueError("Invalid native position archive")
        bounds = np.asarray([spec["joint_limits_rad"][name] for name in names])
        bounded_q = np.clip(q, bounds[:, 0], bounds[:, 1])
        if (deviation := float(np.max(np.abs(bounded_q - q)))) > 1e-5:
            raise ValueError(f"Reference position is outside the native limits by {deviation} rad")
        if dq is not None:
            if dq.shape != q.shape or not np.isfinite(dq).all():
                raise ValueError("Invalid native velocity archive")
            speed = np.array([spec["joint_velocity_limits_rad_s"][name] for name in names])
            if (deviation := float(np.max(np.abs(dq) - speed))) > 1e-5:
                raise ValueError(f"Reference velocity is outside the native limits by {deviation} rad/s")
            dq = np.clip(dq, -speed, speed)
        executed = 0
        for start in range(0, len(ticks), 12):
            batch = []
            for i in range(start, min(start + 12, len(ticks))):
                action = {"type": "joint_position", "steps": int(ticks[i]),
                          "positions_rad": dict(zip(names, bounded_q[i].tolist(), strict=True))}
                if dq is not None:
                    action["velocity_rad_s"] = dict(zip(names, dq[i].tolist(), strict=True))
                batch.append(action)
            result = robot.submit(batch)
            executed += len(batch)
            if result["executed_rows"] != len(batch) or result["executed_steps"] != executed:
                raise RuntimeError(f"Reference stopped at {result['executed_steps']} of {executed} ticks")
            if executed % 2400 < len(batch):
                print(f"{executed}/{len(ticks)} physics ticks", flush=True)
    # Keep the selector centered after the captured controls so the final reading can settle.
    result = robot.submit([{"type": "wait", "steps": 24}])
    executed += 24
    if result["executed_rows"] != 1 or result["executed_steps"] != executed:
        raise RuntimeError("The final center-off observation was interrupted")
    print(f"Completed {executed} physics ticks", flush=True)


if __name__ == "__main__":
    main()
