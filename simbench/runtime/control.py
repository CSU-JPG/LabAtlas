"""Generate consistent physical-tick position targets across capture boundaries."""
from itertools import repeat
import math

from .core import bounded_gripper


def target_samples(session, target, action):
    count = action["steps"]
    if action.get("interpolate") != "linear":
        return repeat(target, count)
    offset, total = action.get("_ramp", (0, count))
    if offset == 0:
        session.ramp_start = session.target.copy()
    start = session.ramp_start
    delta = target - start
    return (target if tick == total else start + delta * (tick / total)
            for tick in range(offset + 1, offset + count + 1))


def command_readback(targets, efforts, joints, grippers):
    return {
        "joint_targets_rad": {name: float(targets[index]) for name, index in joints.items()},
        "joint_effort_readback_nm": {name: float(efforts[index]) for name, index in joints.items()},
        "gripper_targets_m": {side: [float(targets[index]) for index in pair] for side, pair in grippers.items()},
    }


FINGER_SPEED_M_S = 0.05


def _bounded(value, bounds):
    return (type(value) in (int, float) and math.isfinite(value)
            and bounds[0] <= value <= bounds[1])


def validated_action(action, positions, velocities, grippers, *, gripper_velocities=None):
    if set(action) - {"type", "steps", "positions_rad", "velocity_rad_s", "grippers_m", "gripper_velocity_m_s", "interpolate", "_ramp"}:
        raise ValueError("Unknown action fields")
    ticks = action.get("steps")
    if type(ticks) is not int or not 1 <= ticks <= 120:
        raise ValueError("Invalid action tick count")
    if action.get("type") == "wait":
        if set(action) != {"type", "steps"}:
            raise ValueError("Wait cannot contain targets")
        return ticks, {}, {}, {}
    if action.get("type") != "joint_position":
        raise ValueError("Unknown action type")
    arm = action.get("positions_rad", {})
    feed = action.get("velocity_rad_s", {})
    grip = action.get("grippers_m", {})
    if not all(isinstance(value, dict) for value in (arm, feed, grip)) or not (arm or grip):
        raise ValueError("Joint action must contain arm or gripper targets")
    if any(name not in positions or not _bounded(value, positions[name]) for name, value in arm.items()):
        raise ValueError("Out-of-range arm target")
    if any(name not in arm or name not in velocities
           or not _bounded(value, (-velocities[name], velocities[name])) for name, value in feed.items()):
        raise ValueError("Out-of-range rotational feed-forward target")
    if any(name not in grippers or not bounded_gripper(value, *grippers[name], pair=True) for name, value in grip.items()):
        raise ValueError("Out-of-range gripper target")
    finger_feed = action.get("gripper_velocity_m_s", {})
    if gripper_velocities is None:
        gripper_velocities = dict.fromkeys(grippers, FINGER_SPEED_M_S)
    if (not isinstance(finger_feed, dict) or any(
            side not in grip or side not in gripper_velocities or not bounded_gripper(
                value, -gripper_velocities[side], gripper_velocities[side], pair=True)
            for side, value in finger_feed.items())):
        raise ValueError("Invalid gripper feed-forward target")
    return ticks, arm, feed, grip
