"""Connect the approved scene to physically driven hands and measured instruments."""

from itertools import product
from math import atan2, degrees
from .hydrostatics import Hydrostatics
from .liquid_surface import LiquidSurface
from .slot_clamp import SlotDetent

import carb
import numpy as np
import omni.physx
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt


from .support import TRIM_WHEEL, digit_pad_impulses


DT = 1 / 120
EQUIPMENT = "/World/Equipment/H2MKII"
ROBOTS = {side: f"/World/Robots/PiPER_{side.title()}_Mount/Robot"
          for side in ("left", "right")}
HANDS = {side: f"{path}/link6/tcp/Revo2/hand_base" for side, path in ROBOTS.items()}


class Experiment:
    def __init__(self, stage):
        self.stage = stage
        self.step = 0
        self.stage_id = omni.usd.get_context().get_stage_id()
        self.physx = omni.physx.get_physx_interface()
        self.simulation = omni.physx.get_physx_simulation_interface()
        self.cache = UsdGeom.XformCache()
        self.equipment = stage.GetPrimAtPath(EQUIPMENT)
        self.hull = self.equipment.GetChild("Hull")
        self.trim_wheel = stage.GetPrimAtPath(TRIM_WHEEL)
        self.pointer = self.equipment.GetChild("Pointer")
        self.hull_id = PhysicsSchemaTools.sdfPathToInt(self.hull.GetPath())
        self.detent = SlotDetent(self.equipment)
        self.surface = UsdGeom.Mesh(self.equipment.GetChild("WaterSurface"))
        self.liquid = LiquidSurface()
        equipment_pose = self.cache.GetLocalToWorldTransform(self.equipment)
        self.equipment_inverse = equipment_pose.GetInverse()
        self.water_z = equipment_pose.Transform(
            Gf.Vec3d(0, 0, self.equipment.GetAttribute("lab:waterHeight").Get()))[2]
        tank_frame = np.asarray(equipment_pose)
        self.hydro = Hydrostatics(*self.equipment.GetAttribute("lab:hullDimensions").Get(),
                                 water_z=self.water_z, tank_origin=tank_frame[3, :3],
                                 tank_axes=tank_frame[:3, :3])
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide", "proxy"])
        tank = bounds.ComputeWorldBound(self.equipment.GetChild("Tank")).ComputeAlignedRange()
        self.tank_low, self.tank_high = np.array(tank.GetMin()), np.array(tank.GetMax())
        self.hand_parts = {}
        self.id_paths = {}
        self.contacts = []
        self.instrument_contacts = []
        self.grip_actor = str(self.detent.grip.GetPath())
        self.instrument_actors = frozenset(
            str(part.GetPath()) for part in (self.hull, self.detent.shaft, self.detent.grip))
        for part in (self.hull, self.detent.grip, self.detent.shaft, self.pointer):
            PhysxSchema.PhysxContactReportAPI.Apply(part).CreateThresholdAttr().Set(0.0)
        for side, root in ROBOTS.items():
            parts = []
            for body in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr().Set(0.0)
                if "/Revo2/" in str(body.GetPath()):
                    box = bounds.ComputeUntransformedBound(body).ComputeAlignedRange()
                    if not box.IsEmpty():
                        corners = np.asarray(list(product(*zip(box.GetMin(), box.GetMax()))))
                        parts.append((body, corners))
            self.hand_parts[side] = parts
        left_hand = HANDS["left"].rsplit("/", 1)[0]
        self.contact_subscription = self.simulation.subscribe_contact_report_events(self.detect_contacts)
        self.hull_hand_loads = []
        self.hull_load_subscription = None
        self.previous_pose = None
        self.water_force_N = np.zeros(3)
        self.drives = {}
        self.targets = {}

    def decode(self, path_id):
        if path_id not in self.id_paths:
            self.id_paths[path_id] = str(PhysicsSchemaTools.intToSdfPath(path_id))
        return self.id_paths[path_id]

    def detect_contacts(self, headers, contact_data):
        for header in headers:
            a, b = (self.decode(header.actor0), self.decode(header.actor1))
            side = next((side for side, root in ROBOTS.items() if a.startswith(root)
                         or b.startswith(root)), None)
            internal = a != b and a in self.instrument_actors and b in self.instrument_actors
            if not internal and (side is None or not (a.startswith(EQUIPMENT) or b.startswith(EQUIPMENT))):
                continue
            contacts = [contact_data[i] for i in range(
                header.contact_data_offset, header.contact_data_offset + header.num_contact_data)]
            if not contacts:
                continue
            impulse = sum(np.linalg.norm(np.asarray(contact.impulse)) for contact in contacts)
            contact = {"actors": [a, b], "colliders": [self.decode(header.collider0),
                                                     self.decode(header.collider1)],
                       "impulse_Ns": float(impulse),
                       "points_m": [list(point.position) for point in contacts]}
            if internal:
                contact["normals"] = [list(point.normal) for point in contacts]
                contact["separations_m"] = [float(point.separation) for point in contacts]
                self.instrument_contacts.append(contact)
            elif impulse > 1e-8:
                if (str(self.hull.GetPath()) in (a, b)
                        or TRIM_WHEEL in (a, b)):
                    contact["normals"] = [list(point.normal) for point in contacts]
                    contact["impulses_Ns"] = [list(point.impulse) for point in contacts]
                self.contacts.append(contact)

    def record_hull_loads(self):
        """Collect external hand loads on the hull, including tangential friction."""
        def receive(headers, normal_points, friction_anchors):
            sides = {side: root + "/link6/tcp/Revo2/" for side, root in ROBOTS.items()}
            for header in headers:
                actors = (self.decode(header.actor0), self.decode(header.actor1))
                if str(self.hull.GetPath()) not in actors:
                    continue
                body = actors.index(str(self.hull.GetPath()))
                side = next((name for name, prefix in sides.items() if actors[1-body].startswith(prefix)), None)
                if side is None:
                    continue
                sign = 1 if body == 0 else -1
                normal = sum(normal_points[i].impulse[2] for i in range(
                    header.contact_data_offset, header.contact_data_offset + header.num_contact_data))
                friction = sum(friction_anchors[i].impulse[2] for i in range(
                    header.friction_anchors_offset, header.friction_anchors_offset + header.num_friction_anchors_data))
                if normal or friction:
                    self.hull_hand_loads.append({"hand": side, "actor": actors[1-body],
                        "hull_collider": self.decode((header.collider0, header.collider1)[body]),
                        "normal_z_Ns": sign*normal, "friction_z_Ns": sign*friction})
        self.hull_load_subscription = self.simulation.subscribe_full_contact_report_events(receive)

    def start(self):
        self.physx.force_load_physics_from_usd()
        self.physx.start_simulation()
        for side, path in ROBOTS.items():
            joints = {prim.GetName(): prim for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path))
                      if prim.IsA(UsdPhysics.RevoluteJoint)}
            command_names = [f"{side}_joint{i}" for i in range(1, 7)]
            command_names += [f"{side}_hand_{finger}_joint"
                              for finger in ("index", "middle", "ring", "pinky")]
            command_names += [f"{side}_hand_thumb_joint{i}" for i in (1, 2)]
            controlled = [joints[name] for name in command_names]
            self.drives[side] = [UsdPhysics.DriveAPI(prim, "angular").GetTargetPositionAttr()
                                 for prim in controlled]
            if not all(self.drives[side]):
                raise RuntimeError(f"Missing a native drive on the {side} hand or arm")
            self.targets[side] = np.deg2rad([attr.Get() for attr in self.drives[side]])
    def drive(self, target):
        # Compare in the same authored units as the native trace replay.
        for side, command in target.items():
            for drive, value in zip(self.drives[side], np.rad2deg(command), strict=True):
                if abs(drive.Get() - value) > 1e-10:
                    drive.Set(float(value))
            self.targets[side] = command.copy()

    def applied_force(self, path, force, position):
        self.simulation.apply_force_at_pos(
            self.stage_id, PhysicsSchemaTools.sdfPathToInt(path),
            carb.Float3(*(item * DT for item in force)), carb.Float3(*position), "Impulse")

    def advance(self, target):
        self.drive(target)
        self.cache.Clear()
        hull_matrix = self.cache.GetLocalToWorldTransform(self.hull)
        matrix = np.asarray(hull_matrix)
        origin, axes = matrix[3, :3], matrix[:3, :3]
        speed, spin = np.zeros(3), np.zeros(3)
        if self.previous_pose is not None:
            previous_origin, previous_axes = self.previous_pose
            speed = (origin - previous_origin) / DT
            spin = np.cross(previous_axes, axes).sum(axis=0) / (2 * DT)
        self.previous_pose = origin.copy(), axes.copy()
        center, buoyancy, restoring_torque = self.hydro.loads(origin, axes, speed, spin)
        self.water_force_N = buoyancy.copy()
        self.applied_force(self.hull.GetPath(), buoyancy, center)
        self.simulation.apply_torque(self.stage_id, self.hull_id, carb.Float3(*restoring_torque))
        self.contacts.clear()
        self.hull_hand_loads.clear()
        self.instrument_contacts.clear()
        self.simulation.simulate(DT, (self.step + 1) * DT)
        self.simulation.fetch_results()
        self.physx.update_transformations(False, True)
        self.liquid.advance(spin if np.any(buoyancy) else np.zeros(3), DT)
        self.step += 1
        if self.step % 4 == 0:
            local = np.asarray(hull_matrix * self.equipment_inverse)
            points, _ = self.liquid.points(local[3, :3], local[:3, :3])
            self.surface.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            self.surface.GetExtentAttr().Set(
                [Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])

    def hand_clearance(self, parts):
        clouds = []
        for part, points in parts:
            pose = np.asarray(self.cache.GetLocalToWorldTransform(part))
            clouds.append(points @ pose[:3, :3] + pose[3, :3])
        mins = np.min(np.concatenate(clouds), axis=0)
        maxs = np.max(np.concatenate(clouds), axis=0)
        outside = bool(np.any((maxs[:2] < self.tank_low[:2] - .005)
                              | (mins[:2] > self.tank_high[:2] + .005)))
        return outside

    def observe(self):
        self.cache.Clear()
        pose = self.cache.GetLocalToWorldTransform(self.hull)
        axis_x = pose.TransformDir(Gf.Vec3d(1, 0, 0))
        heel = degrees(atan2(-axis_x[2], np.hypot(*axis_x[:2])))
        needle = self.cache.GetLocalToWorldTransform(self.pointer).TransformDir(Gf.Vec3d(0, 0, -1))
        local_needle = pose.GetInverse().TransformDir(needle)
        shaft, _ = self.detent.measure(self.cache)
        hull_z = pose.ExtractTranslation()[2]
        row = {
            "step": self.step, "time_s": self.step * DT,
            "afloat": bool(self.tank_low[2] + .016 < hull_z < self.water_z - .005),
            "hull_position_m": list(pose.ExtractTranslation()),
            "water_force_N": self.water_force_N.tolist(),
            "hull_rotation": np.asarray(pose.ExtractRotationMatrix()).T.tolist(),
            "shaft_m": list(shaft),
            "shaft_rotation_hull": np.asarray((
                self.cache.GetLocalToWorldTransform(self.detent.shaft) * pose.GetInverse()
            ).ExtractRotationMatrix()).T.tolist(),
            "instrument_contacts": self.instrument_contacts.copy(),
            "heel_deg": heel,
            "pointer_deg": degrees(atan2(local_needle[0], -local_needle[2])),
            "contacts": self.contacts.copy(),
        }
        if self.trim_wheel:
            trim = self.cache.GetLocalToWorldTransform(self.trim_wheel).ExtractTranslation()
            row["trim_position_hull_m"] = list(pose.GetInverse().Transform(trim))
        if self.hull_load_subscription is not None:
            row["hull_hand_loads"] = self.hull_hand_loads.copy()
        for side, parts in self.hand_parts.items():
            row[f"{side}_clear"] = self.hand_clearance(parts)
            row[f"{side}_equipment"] = any(
                any(p.startswith(ROBOTS[side]) for p in c["actors"]) for c in self.contacts
            )
            forces = digit_pad_impulses(row, side)
            row[f"{side}_support"] = forces[0] > 0 and sum(forces[1:]) > 0
        return row
