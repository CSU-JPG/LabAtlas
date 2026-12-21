"""Arm targets, tool poses, contact pairs and joint trajectories."""

import math

import numpy as np
from scipy.spatial.transform import Rotation



def array(value):
    return np.asarray(value.numpy() if hasattr(value, 'numpy') else value, dtype=float)


def under(path, root):
    return path == root or path.startswith(root + '/')


def smooth(u):
    return u ** 3 * (10 + u * (-15 + 6 * u))


def pose_matrix(position, quaternion_wxyz):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.roll(quaternion_wxyz, -1)).as_matrix()
    matrix[:3, 3] = np.asarray(position, float)
    return matrix


def relative_axis_displacement(body, part, axis=2):
    return float((np.linalg.inv(body) @ part)[axis, 3])


def grasp_transform(tcp, body):
    return np.linalg.inv(tcp) @ body


def grasp_error(tcp, body, expected):
    measured = grasp_transform(tcp, body)
    # Evaluate slip where the fingers grip, not at the remote tool origin.
    # A small rotation about the grip can move a long pipette tip several mm.
    local_anchor = np.linalg.inv(expected)[:, 3]
    shift = np.linalg.norm((measured @ local_anchor)[:3])
    angle = Rotation.from_matrix(measured[:3, :3] @ expected[:3, :3].T).magnitude()
    return float(shift), float(angle)


def arm_targets_preserving_grippers(command_reference, indices_by_side, values_by_side):
    """Change only named seven-joint arms; retain every other actuator command."""
    target=np.asarray(command_reference,dtype=float).copy()
    occupied=set()
    for side,values in values_by_side.items():
        indices=list(indices_by_side[side])
        values=np.asarray(values,dtype=float)
        if len(indices)!=7 or values.shape!=(7,) or len(set(indices))!=7:
            raise ValueError('Arm assignments must contain seven distinct joints')
        if occupied.intersection(indices):raise ValueError('Arm joint assignments overlap')
        occupied.update(indices)
        target[indices]=values
    return target

def normal_aligned_press_rotation(axis, yaw_degrees=180.):
    """Orient the pressing finger normal opposite the measured button axis."""
    axis=np.asarray(axis,dtype=float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-12:
        raise ValueError('A finite nonzero button axis is required')
    z=-axis/np.linalg.norm(axis)
    angle=np.deg2rad(yaw_degrees)
    x=np.array([np.cos(angle),np.sin(angle),0.])
    x-=z*np.dot(x,z)
    if np.linalg.norm(x)<1e-6:raise ValueError('Requested press yaw is parallel to button axis')
    x/=np.linalg.norm(x);y=np.cross(z,x)
    return np.column_stack([x,y,z])

def preserve_command_pose_bias(actual_start, commanded_start, actual_goal):
    """Apply the requested rigid motion without discarding actuator deflection."""
    actual_start=np.asarray(actual_start,dtype=float)
    commanded_start=np.asarray(commanded_start,dtype=float)
    actual_goal=np.asarray(actual_goal,dtype=float)
    if any(m.shape!=(4,4) or not np.isfinite(m).all()
           for m in (actual_start,commanded_start,actual_goal)):
        raise ValueError('Finite 4x4 poses are required')
    return actual_goal@np.linalg.inv(actual_start)@commanded_start


class ContactPairs:
    def __init__(self):
        self.active = {}
    def update(self, colliders, actors, event):
        key = tuple(sorted(colliders))
        if event == 1:  # PhysX CONTACT_LOST, including headers with no contact data.
            self.active.pop(key, None)
        elif event in (0, 2):  # CONTACT_FOUND / CONTACT_PERSIST.
            self.active[key] = tuple(actors)
        else:
            raise ValueError('Unknown native contact event: ' + str(event))
    def between(self, first, second):
        def under(path, root):
            return path == root or path.startswith(root + '/')
        return any(any(under(p, first) for p in pair) and
                   any(under(p, second) for p in pair)
                   for pair in self.active.values())

    def on_collider(self, actor, collider):
        """Match a specific collision shape on a moving or static support."""
        return any(actor in actors and collider in colliders
                   for colliders, actors in self.active.items())


async def follow_cartesian_waypoints(controller, targets, minimum_seconds):
    """Follow a native trajectory while the contact and tracking gates stay active."""
    from . import scene

    c = controller
    ids = np.asarray(c.ids, dtype=int)

    def velocity_target(value):
        # Bimanual controllers resend their cached whole-robot target in tick.
        # Keep that cache consistent while preserving the other arm/fingers.
        if hasattr(c, 'qd'):
            c.qd[ids] = value
        c.view.set_dof_velocity_targets(value[None, :], dof_indices=ids)

    try:
        from isaacsim.robot_motion.motion_generation import LulaCSpaceTrajectoryGenerator
        if ids.tolist() != list(c.meta['robot']['indices']['right']['arm']):
            raise RuntimeError('Unexpected right-arm trajectory joint mapping')
        if not math.isfinite(float(minimum_seconds)) or minimum_seconds < 0:
            raise ValueError('Finite nonnegative trajectory duration required')
        values = [c.q[ids].copy()]
        for target in targets:
            value = target[ids]
            if not np.isfinite(value).all():
                raise RuntimeError('Nonfinite Cartesian waypoint')
            if np.max(np.abs(value-values[-1])) >= 1e-6:
                values.append(value.copy())
        if len(values) == 1:
            return
        generator = LulaCSpaceTrajectoryGenerator(**c.ik.config)
        if generator.get_active_joints() != [f'panda_joint{i}' for i in range(1,8)]:
            raise RuntimeError('Unexpected native trajectory joint mapping')
        lower, upper = c.ik.limits['right']
        generator.set_c_space_position_limits(lower, upper)
        generator.set_c_space_velocity_limits(np.full(7,.4))
        generator.set_c_space_acceleration_limits(np.full(7,1.))
        generator.set_c_space_jerk_limits(np.full(7,10.))
        curve = generator.compute_c_space_trajectory(np.asarray(values))
        if curve is None:
            raise RuntimeError('Native continuous physical trajectory unavailable')
        native_seconds = float(curve.end_time-curve.start_time)
        if not math.isfinite(native_seconds) or native_seconds <= 0:
            raise RuntimeError('Invalid native trajectory duration')
        count = max(1, math.ceil(max(float(minimum_seconds),native_seconds)/scene.DT))
        rate = native_seconds/(count*scene.DT)
        for k in range(1,count+1):
            result = curve.get_joint_targets(min(curve.end_time,curve.start_time+native_seconds*k/count))
            if result is None:
                raise RuntimeError('Native trajectory returned no bounded sample')
            q, velocity = (np.asarray(value,dtype=float) for value in result)
            scaled = velocity*rate
            if q.shape != (7,) or scaled.shape != (7,) or not np.isfinite(q).all() or not np.isfinite(scaled).all():
                raise RuntimeError('Invalid native position or velocity target')
            if np.any(q < lower-1e-6) or np.any(q > upper+1e-6):
                raise RuntimeError('Native physical trajectory exceeded joint limits')
            if np.max(np.abs(scaled)) > .400001:
                raise RuntimeError('Native physical trajectory exceeded velocity target limit')
            c.q[ids] = q
            velocity_target(scaled)
            await c.tick()
            error = float(np.max(np.abs(array(c.view.get_dof_positions())[0,ids]-q)))
            if error > .035:
                raise RuntimeError('Continuous physical tracking obstruction: '+str(error))
        c.events.append(dict(phase=c.phase,continuous_native=True,
                             duration_s=count*scene.DT,native_duration_s=native_seconds,
                             native_velocity_targets=True,velocity_time_scale=rate))
    finally:
        # Desired drive velocity only; never overwrite measured physical state.
        # This also clears stale targets on no-motion returns and exceptions.
        velocity_target(np.zeros(len(ids)))


def screened_joint_route(control, start, goal, bounds, hand_points, record):
    """Connect measured arm postures and recheck every returned interpolation."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)

    def clear(configurations):
        return control.clears_bench(configurations, fixture_bounds=bounds, hand_points=hand_points)

    def edge(source, target):
        count = max(1, int(np.ceil(np.max(abs(target - source)) / .035)))
        return list(np.linspace(source, target, count + 1)[1:])

    start_clear = clear([start])
    if not start_clear or not clear([goal]):
        record["unclear_endpoint"] = "start" if not start_clear else "goal"
        return None
    direct = edge(start, goal)
    if clear(direct):
        return direct
    lower = control.lower[control.arm_indices] + .012
    upper = control.upper[control.arm_indices] - .012
    rng = np.random.default_rng(32)
    trees = [[(start, None)], [(goal, None)]]

    def extend(tree, target, connect=False):
        distances = [np.linalg.norm(row[0] - target) for row in tree]
        current = int(np.argmin(distances))
        while True:
            source = tree[current][0]
            delta = target - source
            distance = float(np.max(abs(delta)))
            if distance <= 1e-7:
                return current, True
            next_pose = source + min(1., .14 / distance) * delta
            if not clear(edge(source, next_pose)):
                return current, False
            tree.append((next_pose, current))
            current = len(tree) - 1
            if distance <= .14:
                return current, True
            if not connect:
                return current, False

    def history(tree, index):
        result = []
        while index is not None:
            joints, index = tree[index]
            result.append(joints)
        return result

    for iteration in range(1800):
        i = iteration % 2
        first, second = trees[i], trees[1 - i]
        if iteration % 6 == 0:
            sample = second[0][0]
        elif iteration % 3:
            center = (1-float(iteration % 23) / 22.) * start + float(iteration % 23) / 22. * goal
            sample = np.clip(center + rng.normal(scale=.58, size=7), lower, upper)
        else:
            sample = rng.uniform(lower, upper)
        near, _ = extend(first, sample)
        other, reachable = extend(second, first[near][0], connect=True)
        if not reachable:
            continue
        a, b = history(first, near), history(second, other)
        if i:
            a, b = b, a
        route = list(reversed(a)) + b[1:]
        selected = [route[0]]
        while len(route) > 1:
            for index in range(len(route) - 1, 0, -1):
                piece = edge(route[0], route[index])
                if clear(piece):
                    selected.extend(piece)
                    route = route[index:]
                    break
            else:
                return None
        record["joint_search_nodes"] = sum(len(tree) for tree in trees)
        record["joint_search_waypoints"] = len(selected)-1
        return selected[1:]
    record["joint_search_nodes"] = sum(len(tree) for tree in trees)
    return None
