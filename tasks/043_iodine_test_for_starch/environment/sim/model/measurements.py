import math
import numpy as np
from scipy.spatial.transform import Rotation

CUPS = ("starch_cup","water_cup")

def _under(path, root):
    return path == root or path.startswith(root + "/")

def _rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q, dtype=float), -1))


class Measurements:
    CONTACT_MEMORY_S = .08
    QUIET_SPEED_MAX_MPS = .003
    QUIET_ANGULAR_SPEED_MAX_RADPS = .05

    def _touching(self, root_a, root_b, now, recent=None):
        age = self.CONTACT_MEMORY_S if recent is None else recent
        return any(t >= now-age and ((_under(a, root_a) and _under(b, root_b)) or
            (_under(b, root_a) and _under(a, root_b))) for (a, b), t in list(self.contacts.items()))

    def bilateral(self, name, side, now):
        info, arm = self.r.meta["objects"][name], self.r.meta["robot"]["arms"][side]
        return all(self._touching(info["root"], arm[f], now) for f in ("left_finger", "right_finger"))

    def _press_contact(self, name, now):
        root = self.r.meta["objects"][name]["actuator_root"]
        return any(self._touching(root, arm[f], now) for arm in self.r.meta["robot"]["arms"].values()
                   for f in ("left_finger", "right_finger"))

    def _home_pose(self, name, state):
        actual, home = state["objects"][name], self.r.meta["objects"][name]
        delta = float(np.linalg.norm(np.asarray(actual["position_m"]) - home["home_position_m"]))
        angle = (_rotation(actual["quaternion_wxyz"]) * _rotation(home["home_quaternion_wxyz"]).inv()).magnitude()
        return (delta <= self.a["home_position_tolerance_m"] and
                angle <= math.radians(self.a["home_angle_tolerance_deg"]))

    def _home(self, name, state, quiet=False):
        actual = state["objects"][name]
        speed = float(np.linalg.norm(actual["linear_velocity_mps"]))
        omega = float(np.linalg.norm(actual["angular_velocity_radps"]))
        return (self._home_pose(name, state) and
                speed <= (min(self.a["released_speed_max_mps"], self.QUIET_SPEED_MAX_MPS) if quiet else self.a["released_speed_max_mps"]) and
                omega <= (self.QUIET_ANGULAR_SPEED_MAX_RADPS if quiet else .15))

    def _relative_q(self, name, state):
        body, actuator = state["objects"][name], state["actuators"][name]
        offset = np.asarray(actuator["position_m"]) - body["position_m"]
        return float(_rotation(body["quaternion_wxyz"]).inv().apply(offset)[2])

    def _nozzle(self, name, state):
        body = state["objects"][name]
        info = self.r.meta["objects"][name]
        position = np.asarray(body["position_m"]) + _rotation(body["quaternion_wxyz"]).apply(info["nozzle_local_m"])
        radius = float(info["tool_profile"].get("nozzle_outer_radius_m", .002))
        result = {}
        for cup in CUPS:
            obj, liquid = state["objects"][cup], state["cups"][cup]
            rotation = _rotation(obj["quaternion_wxyz"])
            local = rotation.inv().apply(position-np.asarray(obj["position_m"]))
            surface = rotation.inv().apply(np.asarray(liquid["liquid_surface_world_m"])-obj["position_m"])
            radial = float(np.linalg.norm(local[:2]))
            result[cup] = dict(clearance_m=float(local[2]-surface[2]), radial_offset_m=radial,
                inside_opening=bool(radial+radius <= liquid["opening_radius_m"]-.0001),
                nozzle_world_m=position.tolist())
        return result

    def _iodine_target(self, state):
        geometry = self._nozzle("iodine", state)
        targets = [cup for cup, g in geometry.items()
                   if g["inside_opening"] and g["clearance_m"] > 0.0]
        return (targets[0] if len(targets) == 1 else None), geometry

    def _shake_measurement(self, rows):
        values = list(rows)
        positions = np.asarray([r["position_m"] for r in values])
        differences = np.diff(positions, axis=0)
        rotations = [_rotation(r["quaternion_wxyz"]) for r in values]
        angular = np.asarray([(b*a.inv()).as_rotvec() for a, b in zip(rotations[:-1], rotations[1:])])
        cumulative = np.vstack([np.zeros(3), np.cumsum(angular, axis=0)])
        span = np.ptp(positions, axis=0)
        angular_span = np.ptp(cumulative, axis=0)
        axis, angular_axis = int(np.argmax(span)), int(np.argmax(angular_span))
        def returns(delta, index, extent):
            return (float(np.maximum(delta[:, index], 0).sum()) >= extent*.4 and
                    float(np.maximum(-delta[:, index], 0).sum()) >= extent*.4)
        translation_returns = bool(span[axis] >= .004 and returns(differences, axis, span[axis]))
        rotation_returns = bool(angular_span[angular_axis] >= math.radians(3) and
                                returns(angular, angular_axis, angular_span[angular_axis]))
        duration = values[-1]["time_s"]-values[0]["time_s"]
        active = sum((b["time_s"]-a["time_s"]) for a, b in zip(values[:-1], values[1:])
                     if b["motion_speed_mps"] >= self.a["shake_min_speed_mps"])
        path = float(np.linalg.norm(differences, axis=1).sum() + .025*np.linalg.norm(angular, axis=1).sum())
        return dict(start_s=values[0]["time_s"], end_s=values[-1]["time_s"], duration_s=duration,
            active_fraction=active/max(duration, 1e-9), translation_span_m=span.tolist(),
            angular_span_deg=np.rad2deg(angular_span).tolist(), equivalent_path_length_m=path,
            measured_reciprocating_motion=translation_returns or rotation_returns,
            maximum_tilt_deg=max(r["tilt_deg"] for r in values),
            maximum_linear_speed_mps=max(r["linear_speed_mps"] for r in values),
            maximum_angular_speed_radps=max(r["angular_speed_radps"] for r in values),
            minimum_lift_m=min(r["lift_m"] for r in values), bilateral_grasp_continuous_with_contact_memory=True)
