import math
import omni.physx
from pxr import PhysicsSchemaTools

def under(p, root):
    return p == root or p.startswith(root + "/")

class Contacts:
    def __init__(self, runtime):
        self.r = runtime
        self.last = {}
        self.errors = []
        self.max_impulse = 0.0
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on)

    def _on(self, headers, data):
        try:
            for h in headers:
                if not h.num_contact_data:
                    continue
                a, b = [str(PhysicsSchemaTools.intToSdfPath(getattr(h, k))) for k in ("actor0", "actor1")]
                impulse = 0.0
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    f = data[j].impulse
                    impulse += math.hypot(float(f[0]), float(f[1]), float(f[2]))
                if impulse > 1e-10:
                    self.last[(a, b)] = self.r.steps / 240.0
                self.max_impulse = max(self.max_impulse, impulse)
        except Exception as exc:
            self.errors.append(repr(exc))

    def bilateral(self, name, side, recent=0.12):
        info = self.r.meta["objects"][name]
        roots = [info["root"]]
        if "bulb_left" in info:
            roots += [info["bulb_left"], info["bulb_right"]]
        arm = self.r.meta["robot"]["arms"][side]
        now = self.r.steps / 240.0
        return all(
            any(
                t >= now - recent
                and ((any(under(a, r) for r in roots) and under(b, arm[f])) or (any(under(b, r) for r in roots) and under(a, arm[f])))
                for (a, b), t in self.last.items()
            )
            for f in ("left_finger", "right_finger")
        )

    def touching_any(self, root_a, root_b, recent=0.10):
        now = self.r.steps / 240.0
        return any(
            t >= now - recent and ((under(a, root_a) and under(b, root_b)) or (under(b, root_a) and under(a, root_b)))
            for (a, b), t in list(self.last.items())
        )

    def close(self):
        self.subscription = None
