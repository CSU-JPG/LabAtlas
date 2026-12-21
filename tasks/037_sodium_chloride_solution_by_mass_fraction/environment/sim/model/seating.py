import math
import numpy as np
from .process import Z
from .scene import BODIES,SALT_BOTTLE,SALT_STOPPER,SALT_SEAT_Z

def seating(cell):
    values={}
    for stopper,bottle in (("stopper6","bottle6"),("stopper3","bottle3")):
        p,r=cell.poses[bottle]
        q,s=cell.poses[stopper]
        local=r.inv().apply(q-p)
        values[bottle]={
            "radial_m":float(np.linalg.norm(local[:2])),
            "plug_base_m":float(local[2]),
            "tilt_rad": float(math.acos(np.clip(np.dot(s.apply(Z), r.apply(Z)), -1., 1.))),
            "support_n":cell.force(BODIES[stopper],BODIES[bottle]),
            "stopper_speed_m_s":float(np.linalg.norm(cell.velocities[stopper][:3])),
        }
    return values

def seated_geometry(values):
    return all(v["radial_m"] < .0019 and .072 < v["plug_base_m"] < .080
               and v["tilt_rad"] < .055 for v in values.values())

def source_seating(cell):
    position, rotation = cell.poses[SALT_BOTTLE]
    plug, plug_rotation = cell.poses[SALT_STOPPER]
    local = rotation.inv().apply(plug - position)
    return {
        "plug_center_local_m": local.tolist(),
        "tilt_rad": float((plug_rotation * rotation.inv()).magnitude()),
        "support_n": cell.force(BODIES[SALT_STOPPER], BODIES[SALT_BOTTLE]),
        "upright": bool(rotation.apply(Z)[2] > .998),
    }

def source_seated_geometry(state):
    x, y, z = state["plug_center_local_m"]
    return (math.hypot(x, y) < .0019 and abs(z - SALT_SEAT_Z) < .0018
            and state["tilt_rad"] < .055 and state["upright"])

