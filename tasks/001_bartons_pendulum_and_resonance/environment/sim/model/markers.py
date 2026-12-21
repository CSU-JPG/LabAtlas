"""Measure whether each observation marker is seated on its own dock."""
import numpy as np
from scipy.spatial.transform import Rotation


class MarkerCheck:
    def __init__(self, robot, pendulums, cfg):
        base = np.asarray(cfg["environment"]["origin_m"])
        markers = pendulums.spec["markers"]
        hardware = pendulums.spec["tag_hardware"]
        self.goals = {name: base + tag["dock"] for name, tag in markers.items()}
        self.orientations = {name: Rotation.from_euler("z", tag["yaw_deg"], degrees=True)
                             for name, tag in markers.items()}
        self.tongue, size = map(np.asarray, hardware["parts"]["Tongue"])
        self.half_size = size / 2
        front, front_size = hardware["seat_parts"]["FrontRail"]
        rear, rear_size = hardware["seat_parts"]["RearRail"]
        self.front_edge = front[1] + front_size[1] / 2
        self.rear_edge = rear[1] - rear_size[1] / 2
        self.views = robot.marker_views

    def measure(self, name, contact):
        view = self.views[name]
        transform = view.get_transforms()[0].astype(float)
        to_slot = self.orientations[name].inv()
        orientation = to_slot * Rotation.from_quat(transform[3:])
        tip = self.tongue - [0, 0, self.half_size[2]]
        tip_in_slot = to_slot.apply(transform[:3] - self.goals[name]) + orientation.apply(tip)
        half_width = float(np.abs(orientation.as_matrix()[1, :2]) @ self.half_size[:2])
        inside = self.front_edge <= tip_in_slot[1] - half_width and tip_in_slot[1] + half_width <= self.rear_edge
        support = float(contact.marker_support(name))
        hand = float(contact.object_load(name))
        speed = float(np.linalg.norm(view.get_velocities()[0, :3]))
        mounted = bool(inside and support > .08 and hand < .055 and speed < .025)
        return {"mounted": mounted, "tongue_tip_m": tip_in_slot.tolist(),
                "tongue_within_rails": bool(inside), "dock_normal_n": support,
                "hand_contact_n": hand, "marker_speed_m_s": speed}
