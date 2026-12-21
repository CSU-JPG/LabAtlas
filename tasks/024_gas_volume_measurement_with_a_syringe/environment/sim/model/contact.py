"""Read PhysX contact reports between robot hands and each apparatus sub-assembly."""
from collections import defaultdict
import numpy as np

from .scene import APPARATUS, ARM, LEFT


class ContactMonitor:
    def __init__(self):
        import omni.physx
        from omni.physx.bindings._physx import ContactEventType

        self.active = (ContactEventType.CONTACT_FOUND, ContactEventType.CONTACT_PERSIST)
        self.forces = defaultdict(float)
        self.sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._callback)

    def _classify(self, path: str):
        if path.startswith(LEFT + "/"):
            return "left_robot"
        if path.startswith(ARM + "/"):
            return "right_robot"
        if not path.startswith(APPARATUS + "/"):
            return None
        part = path[len(APPARATUS) + 1:].split("/")[0]
        if part == "CradleBase":
            return "cradle_base"
        if part == "CradleAssembly":
            return "cradle"
        if part == "Marker1":
            return "marker1"
        if part == "Marker2":
            return "marker2"
        if part == "Marker2LockLever":
            return "lock_lever"
        if part == "ReadingRail":
            return "reading_rail"
        if part == "SyringePlunger":
            return "plunger"
        if part == "SyringeBarrel":
            return "barrel"
        return part.lower()

    def _callback(self, headers, data):
        from pxr import PhysicsSchemaTools

        for h in headers:
            if h.type not in self.active or not h.num_contact_data:
                continue
            a = PhysicsSchemaTools.intToSdfPath(h.actor0).pathString
            b = PhysicsSchemaTools.intToSdfPath(h.actor1).pathString
            ca, cb = self._classify(a), self._classify(b)
            if not ca or not cb:
                continue
            # Only track robot <-> apparatus interactions
            if ca in ("left_robot", "right_robot") and cb not in ("left_robot", "right_robot"):
                key = f"{ca}:{cb}"
            elif cb in ("left_robot", "right_robot") and ca not in ("left_robot", "right_robot"):
                key = f"{cb}:{ca}"
            else:
                continue
            imp = np.zeros(3)
            for c in data[h.contact_data_offset: h.contact_data_offset + h.num_contact_data]:
                imp += (c.impulse[0], c.impulse[1], c.impulse[2])
            self.forces[key] += float(np.linalg.norm(imp))

    def drain(self, dt: float) -> dict:
        out = {k: v / dt for k, v in self.forces.items()}
        self.forces.clear()
        return out

    def close(self):
        self.sub = None
