from collections import deque
from .support import HULL

HZ=120

def upward_hand_loads(row):
    forces = {"left": 0., "right": 0.}
    if "hull_hand_loads" in row:
        for contact in row["hull_hand_loads"]:
            forces[contact["hand"]] += HZ * (contact["normal_z_Ns"] + contact["friction_z_Ns"])
        return forces
    for pair in row["contacts"]:
        if HULL not in pair["actors"]:
            continue
        side = pair["actors"].index(HULL)
        other = pair["actors"][1-side]
        sign = 1 if side == 0 else -1
        for hand in forces:
            if f"/PiPER_{hand.title()}_Mount/" in other and "/Revo2/" in other:
                forces[hand] += sign * HZ * sum(p[2] for p in pair["impulses_Ns"])
    return forces

class Reading:
    """A two-second, unloaded reading with independent groove contact evidence."""
    def __init__(self):
        self.window = deque(maxlen=2*HZ)

    def update(self, row, eligible, seated):
        if not eligible:
            self.window.clear()
            return None
        self.window.append((row["pointer_deg"], row["heel_deg"], seated))
        if len(self.window) < self.window.maxlen:
            return None
        points, heel, contacts = zip(*self.window)
        if max(points) - min(points) > .2 or not any(contacts):
            return None
        if max(abs(a-b) for a, b in zip(heel[12:], heel)) * 10 > .5:
            return None
        return sum(points)/len(points)

