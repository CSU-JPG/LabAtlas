"""PhysX contact report collector for manipulation triggers and unexpected collisions."""
import numpy as np

from .paths import FORMALIN, LUMINOL_VIAL, PEROXIDE, PREP, REACTOR, STIRRER, WATER
from .robot import ROBOT

# A contact deeper than the measured glass wall has crossed the shell.
VIAL_OVERLAP_LIMIT_M = 0.0015

TRACKED = (LUMINOL_VIAL, PREP, WATER, FORMALIN, PEROXIDE, REACTOR, STIRRER)


class Contacts:
    def __init__(self, dt):
        import omni.physx
        self.dt = dt
        self.events = []
        self.vial_deep_contact = False
        self.names = {}
        self._sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_report)

    def _resolve(self, key):
        if key not in self.names:
            from pxr import PhysicsSchemaTools
            self.names[key] = str(PhysicsSchemaTools.intToSdfPath(key))
        return self.names[key]

    def _on_report(self, headers, points):
        for h in headers:
            if not h.num_contact_data:
                continue
            a0, a1 = self._resolve(h.actor0), self._resolve(h.actor1)
            c0, c1 = self._resolve(h.collider0), self._resolve(h.collider1)
            arms = [p for p in (a0, a1) if p.startswith(ROBOT + "/")]
            if not arms:
                continue
            # Ignore intra-arm self-contacts (same side)
            if len(arms) == 2 and arms[0].split("/")[3] == arms[1].split("/")[3]:
                continue
            rows = points[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
            impulse = sum(abs(r.normal[0] * r.impulse[0] + r.normal[1] * r.impulse[1] + r.normal[2] * r.impulse[2]) for r in rows)
            if not self.vial_deep_contact and LUMINOL_VIAL in (a0, a1):
                self.vial_deep_contact = any(row.separation < -VIAL_OVERLAP_LIMIT_M for row in rows)
            force = impulse / self.dt
            if force >= 0.025:
                self.events.append(([a0, a1, c0, c1], force))

    def force(self, pat_a, pat_b):
        return sum(
            f for paths, f in self.events
            if any(pat_a in p for p in paths) and any(pat_b in p for p in paths)
        )

    def clear(self):
        self.events.clear()

    def close(self):
        self._sub = None
