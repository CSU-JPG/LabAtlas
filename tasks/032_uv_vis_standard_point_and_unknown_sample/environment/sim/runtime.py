"""Native UV–Vis controls and synchronized instrument readout."""

import math
from pathlib import Path

import numpy as np

from model.process_model import AbsorbanceProcess
from scoring import Checks, CLOSED_DEG, DWELL_S, PRESS_M, RELEASE_M
from simbench.workcell.native_session import DT, HZ, launch
from simbench.workcell.prismatic_panda import PrismaticPandaWorkcell

SIM = Path(__file__).resolve().parent
BASE = "/World/Experiment"
INSTRUMENT = BASE + "/Instrument/UVVis"
BUTTON = INSTRUMENT + "/MeasureButton"
CELL_PATHS = {sample: f"{BASE}/Cell{sample}/Cuvette" for sample in ("S2", "U")}


class Workcell(PrismaticPandaWorkcell):
    def __init__(self, app, path, setup):
        import omni.physx
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdGeom
        from scipy.spatial.transform import Rotation

        super().__init__(app, path, setup)
        self.settle(.75)
        self.reader = RigidPrim([*CELL_PATHS.values(), INSTRUMENT + "/Lid", BUTTON])
        self.base = Rotation.from_euler("z", setup["instrument_yaw_deg"], degrees=True).as_matrix()
        self.button_origin = np.array(setup["button_rest_world_m"])
        panel = Rotation.from_euler("x", math.atan2(.134, .197))
        self.button_axis = self.base @ panel.apply([0, 0, 1])
        self.targets = setup["targets"]
        self.process = AbsorbanceProcess(setup["process"], setup["samples"])
        self.checks = Checks(self.targets)
        self.contact_pairs = {}
        self.actor_paths = {}
        self.contacts = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)
        self.seated = None
        self.seated_since = 0
        self.lcd = self.stage.GetPrimAtPath(BASE + "/Instrument/LiveLCD/Texture").GetAttribute("inputs:file")
        self.display = setup["display"]
        self.liquid_meshes = {}
        for sample, body in CELL_PATHS.items():
            parent = self.stage.GetPrimAtPath(body + "/Liquid")
            mesh = next((UsdGeom.Mesh(p) for p in parent.GetChildren() if p.IsA(UsdGeom.Mesh)), None)
            if mesh:
                self.liquid_meshes[sample] = (mesh, np.asarray(mesh.GetPointsAttr().Get(), dtype=float))

    def on_contact(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools

        affected = (*CELL_PATHS.values(), BUTTON)
        for header in headers:
            pair = tuple(sorted((header.collider0, header.collider1)))
            if header.type == ContactEventType.CONTACT_LOST:
                self.contact_pairs.pop(pair, None)
                continue
            actors = []
            for code in (header.actor0, header.actor1):
                if code not in self.actor_paths:
                    self.actor_paths[code] = str(PhysicsSchemaTools.intToSdfPath(code))
                actors.append(self.actor_paths[code])
            instrument = next((p for p in actors if p in affected), None)
            if not instrument or not any(p.startswith("/World/DualArm/") and "finger" in p for p in actors):
                continue
            if any(np.linalg.norm(data[i].impulse) >= 1e-10 for i in range(
                    header.contact_data_offset, header.contact_data_offset + header.num_contact_data)):
                self.contact_pairs[pair] = instrument

    def _read(self):
        from scipy.spatial.transform import Rotation

        points, quats = (v.numpy().astype(float) for v in self.reader.get_world_poses())
        rotations = Rotation.from_quat(quats, scalar_first=True).as_matrix()
        return points, rotations

    def _measure(self):
        points, rotations = self._read()
        velocities = self.reader.get_velocities()[0].numpy()
        contacts = set(self.contact_pairs.values())
        observations = {}
        for i, (sample, path) in enumerate(CELL_PATHS.items()):
            tilt = math.degrees(math.acos(float(np.clip(rotations[i, 2, 2], -1, 1))))
            axis = self.base.T @ rotations[i, :, 0]
            yaw = (math.degrees(math.atan2(axis[1], axis[0])) + 90) % 180 - 90
            observations[sample] = {"position_m": points[i], "tilt_deg": tilt,
                                    "yaw_error_deg": abs(yaw), "speed_m_s": float(np.linalg.norm(velocities[i])),
                                    "held": path in contacts}
        lid = self.base.T @ rotations[2]
        lid_angle = math.degrees(math.atan2(lid[2, 1], lid[1, 1]))
        travel = float(-(points[3] - self.button_origin) @ self.button_axis)
        return observations, lid_angle, travel, BUTTON in contacts

    def advance(self, q, dq, step):
        self.drive(q, dq)
        cells, lid_angle, travel, button_contact = self._measure()
        seated = next((s for s in cells if self.checks.placement(cells[s], self.targets["well"][s])[0]), None)
        if seated != self.seated:
            self.seated, self.seated_since = seated, step
        ready = self.seated if step - self.seated_since >= round(DWELL_S * HZ) else None
        self.process.tick(DT, step / HZ, lid_closed=abs(lid_angle) <= CLOSED_DEG, seated_sample=ready,
                          button_down=travel >= PRESS_M, button_released=travel <= RELEASE_M,
                          button_contact=button_contact)
        self.checks.observe(step, cells, lid_angle, travel, self.process)

    def refresh_visuals(self):
        from pxr import Gf, Sdf

        self.lcd.Set(Sdf.AssetPath(str(SIM / "scene" / self.display[self.process.status])))
        _, rotations = self._read()
        for i, sample in enumerate(CELL_PATHS):
            if sample not in self.liquid_meshes:
                continue
            mesh, initial = self.liquid_meshes[sample]
            normal = rotations[i].T[:, 2]
            if normal[2] <= .5:
                continue
            points = initial.copy()
            upper = points[:, 2] > 0
            points[upper, 2] -= points[upper, :2] @ normal[:2] / normal[2]
            mesh.GetPointsAttr().Set([Gf.Vec3f(*v) for v in points])

    def close(self):
        self.contacts = None
        super().close()


def create_session(seed):
    return launch(SIM, seed, Workcell)
