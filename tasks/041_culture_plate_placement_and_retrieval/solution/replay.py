"""Send sparse native target changes from the reference capture through RobotClient."""
from pathlib import Path
import numpy as np

from simbench.client import RobotClient


def load_rows(data, spec):
    joint_limits = spec["joint_limits_rad"]
    speeds = spec["joint_velocity_limits_rad_s"]
    fingers = {side:[f"{side}_gripper_finger_joint{i}" for i in (1,2)]
               for side in spec["gripper_limits_m"]}
    names, wheels = data["names"].tolist(), data["wheels"].tolist()
    if set(names) != set(joint_limits) | {n for fs in fingers.values() for n in fs} or set(wheels) != set(speeds):
        raise ValueError("Reference actuator mapping differs from the running workcell")
    position, speeds_raw = data["positions_rad_and_finger_m"], data["wheel_velocity_rad_s"]
    if position.shape != (len(speeds_raw),len(names)) or speeds_raw.shape[1:] != (len(wheels),):
        raise ValueError("Invalid drive array shape")
    if np.isinf(position).any() or np.isinf(speeds_raw).any():
        raise ValueError("Invalid finite drive array values")
    pending = 0
    for q,dq in zip(position,speeds_raw,strict=True):
        p = {name:float(value) for name,value in zip(names,q,strict=True) if np.isfinite(value)}
        v = {name:float(value) for name,value in zip(wheels,dq,strict=True) if np.isfinite(value)}
        if not p and not v:
            pending += 1
            if pending == 120:
                yield {"type":"wait","steps":pending}
                pending = 0
            continue
        if pending:
            yield {"type":"wait","steps":pending}
            pending = 0
        row = {"type":"joint_position","steps":1}
        g = {side:[p.pop(n) for n in pair] for side,pair in fingers.items() if all(n in p for n in pair)}
        for name in v:
            p[name] = 0.
        for name,value in p.items():
            lo,hi = joint_limits[name]
            if not lo-1e-6 <= value <= hi+1e-6:
                raise ValueError(f"Reference position outside hardware bounds ({name}): {value}")
            p[name] = min(hi,max(lo,value))
        if p:
            row["positions_rad"] = p
        if g:
            row["grippers_m"] = g
        if v:
            row["velocity_rad_s"] = v
        yield row
    if pending:
        yield {"type":"wait","steps":pending}


def main():
    robot = RobotClient(use_proxy=False,timeout=600)
    spec = robot.spec()
    with np.load(Path(__file__).with_name("actions.npz"),allow_pickle=False) as data:
        if data["task_id"].item() != spec["task_id"] or data["physics_hz"].item() != spec["physics_hz"]:
            raise ValueError("Reference archive belongs to a different workcell")
        batch,ticks = [],0
        for action in load_rows(data,spec):
            batch.append(action)
            if len(batch) == 64:
                ticks = submit(robot,batch,ticks)
                batch.clear()
        if batch:
            ticks = submit(robot,batch,ticks)
        if ticks != len(data["positions_rad_and_finger_m"]):
            raise RuntimeError("The reference did not execute every physics tick")
        print(f"Completed {ticks} native ticks",flush=True)


def submit(robot,batch,ticks):
    expected = ticks + sum(row["steps"] for row in batch)
    result = robot.submit(batch)
    if result["executed_rows"] != len(batch) or result["executed_steps"] != expected:
        raise RuntimeError(f"Reference stopped at tick {result['executed_steps']}")
    if ticks//2400 != expected//2400:
        print(f"{expected} native ticks",flush=True)
    return expected


if __name__ == "__main__":
    main()
