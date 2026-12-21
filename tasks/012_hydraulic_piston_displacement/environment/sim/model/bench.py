from collections import defaultdict
import math

import numpy as np
from pxr import Gf, PhysicsSchemaTools, UsdGeom

ARM = "/World/DualArmRobot/RightArm"
LEFT = "/World/DualArmRobot/LeftArm"
APPARATUS = "/World/Apparatus"
INDEX_PATH = ARM + "/Hand/index_link_3"
LEFT_INDEX = LEFT + "/Hand/index_link_3"

PROBE_CENTER = (0.087, 0.0, 0.0)

def bores(spec):
    small = spec["small"]["bore_m"]
    return {"small": small, "large": small * math.sqrt(spec["bore_ratio"])}

def update_oil(stage, root, spec, faces):
    y = spec["cylinder_y_m"]
    floor = spec["fluid_floor_m"]
    for side, z in faces.items():
        part = UsdGeom.Mesh.Get(stage, f"{root}/Static/{side.title()}Oil")
        height = max(0.005, z - floor)
        pos,scale_op = part.GetOrderedXformOps()
        pos.Set(Gf.Vec3d(spec[side]["x_m"], y, floor+height/2))
        scale_op.Set(Gf.Vec3f(1,1,height))

PISTONS = ("SmallPiston", "LargePiston")

class Contacts:
    def __init__(self, center_xy, detailed=False):
        import omni.physx
        from omni.physx.bindings._physx import ContactEventType

        self.active = {ContactEventType.CONTACT_FOUND, ContactEventType.CONTACT_PERSIST}
        self.center_xy = center_xy
        self.impulses = defaultdict(float)
        self.center = None
        self.detailed = detailed
        self.details = defaultdict(float)
        self.sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)

    @staticmethod
    def identify(path):
        if path.startswith(ARM + "/") or path.startswith(LEFT + "/"):
            return "Robot"
        if path.startswith(APPARATUS + "/"):
            return path[len(APPARATUS)+1:].split("/", 1)[0]
        return None

    def on_contact(self, headers, data):
        for h in headers:
            if h.type not in self.active or not h.num_contact_data:
                continue
            paths = [PhysicsSchemaTools.intToSdfPath(actor).pathString for actor in (h.actor0, h.actor1)]
            names = [self.identify(path) for path in paths]
            if names[0] is None or names[1] is None or names[0] == names[1]:
                continue
            names.sort(key=lambda item: (item != "Robot", item))
            if names[0] != "Robot" and names != ["LargePiston", "Weight"]:
                continue
            pair = ":".join(names)
            detail = None
            if self.detailed and pair in ("Robot:Static", "Robot:Weight", "LargePiston:Weight"):
                resolved = [PhysicsSchemaTools.intToSdfPath(getattr(h, f"collider{n}", getattr(h, f"actor{n}"))).pathString
                            for n in (0, 1)]
                detail = " <> ".join(resolved)
            for contact in data[h.contact_data_offset: h.contact_data_offset + h.num_contact_data]:
                impulse = math.hypot(*contact.impulse)
                self.impulses[pair] += impulse
                if detail is not None:
                    self.details[detail] += impulse
                if impulse > 1e-7 and pair == "Robot:SmallPiston":
                    error = math.hypot(contact.position[0] - self.center_xy[0],
                                       contact.position[1] - self.center_xy[1])
                    self.center = error if self.center is None else min(self.center, error)

    def drain(self, dt):
        forces = {name: impulse / dt for name, impulse in self.impulses.items()}
        center = self.center
        self.impulses.clear()
        self.center = None
        details = {name: impulse / dt for name, impulse in self.details.items()}
        self.details.clear()
        return forces, center, details

class HydraulicBench:
    def __init__(self, stage, svi, cfg):
        self.stage = stage
        self.spec = cfg["apparatus"]
        self.origin = np.array(cfg["environment"]["workspace_origin_m"])
        self.area = {side: math.pi * diameter**2/4 for side, diameter in bores(self.spec).items()}
        names = (*PISTONS, "SmallMarker", "LargeMarker", "Weight")
        self.views = {name: svi.create_rigid_body_view(f"{APPARATUS}/{name}") for name in names}
        self.views["RightIndex"] = svi.create_rigid_body_view(INDEX_PATH)
        self.views["LeftIndex"] = svi.create_rigid_body_view(LEFT_INDEX)
        missing = [name for name, view in self.views.items() if view.count != 1]
        if missing:
            raise RuntimeError(f"Physics bodies missing: {missing}")
        self.nominal = np.array([self.spec["small"]["face_m"], self.spec["large"]["face_m"]])
        self.areas = np.array(list(self.area.values()))
    def read(self):
        transforms = {name: view.get_transforms()[0].astype(float) for name, view in self.views.items()}
        result = {name: transform[:3] - self.origin for name, transform in transforms.items()}
        for name, local_tip in (("RightIndex", PROBE_CENTER), ("LeftIndex", (0.052, 0.0, 0.0))):
            q = transforms[name][3:7]
            vec = np.asarray(local_tip)
            cross = 2 * np.cross(q[:3], vec)
            result[name] += vec + q[3] * cross + np.cross(q[:3], cross)
        for name in PISTONS:
            result[f"{name}_vz"] = float(self.views[name].get_velocities()[0, 2])
        result["weight_speed_m_s"] = float(np.linalg.norm(self.views["Weight"].get_velocities()[0, :3]))
        return result

    def volume_residual_ml(self, state):
        positions = np.array([state[name][2] for name in PISTONS])
        return float(self.areas @ (positions - self.nominal)) * 1e6

    def draw(self, state):
        update_oil(self.stage, APPARATUS, self.spec, {
            "small": state["SmallPiston"][2],
            "large": state["LargePiston"][2],
        })

