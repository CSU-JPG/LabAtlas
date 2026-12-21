"""Stepping, contact reporting and measured state for the microscope workcell."""
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.physx
import omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

from .microscope_scene import set_incident_light

ROOT = Path(__file__).resolve().parents[1]
SCOPE = "/World/Instruments/Microscope"
PAN = tuple("/World/Instruments/" + name + "/Body" for name in ("AntherPan", "StigmaPan"))
HEAD = SCOPE + "/Head"
KNOB = SCOPE + "/FocusKnobs"
STAGE = SCOPE + "/Body"
TABLE = "/World/WorktopCollider"
ARMS = ("/World/Robot/Left", "/World/Robot/Left/Right")
HANDS = tuple(path + "/panda_hand" for path in ARMS)
FINGERS = tuple(tuple(path + "/panda_" + side + "finger" for side in ("left", "right")) for path in ARMS)
DT = 1 / 120
BODY_PATHS = (*PAN, HEAD, KNOB, STAGE, *HANDS, *FINGERS[0], *FINGERS[1])


def world_frame(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f"Missing scene prim: {path}")
    return UsdGeom.XformCache().GetLocalToWorldTransform(prim)


def point(stage, path):
    return np.array(world_frame(stage, path).ExtractTranslation())


def apply(pose, local):
    return pose[:3] + Rotation.from_quat(pose[3:]).apply(local)


def side_of(path):
    if path.startswith(ARMS[1] + "/"):
        return 1
    if path.startswith(ARMS[0] + "/"):
        return 0
    return None


class Workcell:
    def __init__(self, path, config):
        self.free_clearance = config["execution"]["free_clearance_m"]
        self.context = omni.usd.get_context()
        if not self.context.open_stage(str(path)):
            raise RuntimeError(f"Cannot load {path}")
        self.stage = self.context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(self.stage.GetCompositionErrors())
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        optics = config["scope"]
        set_incident_light(self.stage, SCOPE, optics, optics["incident_illumination"])
        for name in ("AntherPan", "StigmaPan"):
            path = "/World/Instruments/" + name
            placement = config["placements"][name]
            measured = world_frame(self.stage, path)
            yaw = Rotation.from_matrix(np.array(measured.ExtractRotationMatrix()).T).as_euler("zyx", degrees=True)[0]
            if (not np.allclose(measured.ExtractTranslation(), placement["translation_m"], atol=1e-6) or
                    not np.isclose(yaw, placement.get("yaw_degrees", 0.), atol=1e-5)):
                raise ValueError(f"Configured placement differs from the prepared scene for {name}")
        if config["execution"].get("self_collision", False):
            root = self.stage.GetPrimAtPath(ARMS[0])
            PhysxSchema.PhysxArticulationAPI.Apply(root).CreateEnabledSelfCollisionsAttr(True)
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                path = str(prim.GetPath())
                if path.startswith(("/World/Robot/Left", "/World/Instruments")):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.physics = omni.physx.get_physx_simulation_interface()
        self.physx = omni.physx.get_physx_interface()
        stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        self.events = {}
        self.contact_views = {}
        self.clock = 0
        self.physics.attach_stage(stage_id)
        self._simulate()
        self.view = tensors.create_simulation_view("numpy", stage_id=stage_id)
        self.robot = self.view.create_articulation_view(ARMS[0])
        self.dofs = list(self.robot.dof_paths[0])
        self.arm = [sorted((i for i, name in enumerate(self.dofs) if side_of(name) == a
                            and name.rsplit("/", 1)[-1].startswith("panda_joint")), key=lambda i:self.dofs[i][-1])
                    for a in range(2)]
        self.finger = [sorted((i for i, name in enumerate(self.dofs) if side_of(name) == a
                               and "panda_finger_joint" in name), key=lambda i:self.dofs[i][-1]) for a in range(2)]
        if self.robot.count != 1 or len(self.dofs) != 18 or any(len(v) != 7 for v in self.arm):
            raise RuntimeError(f"Unexpected assembled articulation: {self.dofs}")
        self.body = {path:self.view.create_rigid_body_view(path) for path in BODY_PATHS}
        display = "/World/Instruments/Display/Body"
        robot_bodies = [
            str(prim.GetPath()) for prim in self.stage.Traverse()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and side_of(str(prim.GetPath())) is not None
            and not str(prim.GetPath()).endswith("/panda_link0")
        ]
        instruments = (*PAN, HEAD, KNOB, STAGE, display, TABLE)
        for path in robot_bodies:
            side = side_of(path)
            filters = [*instruments, *(other for other in robot_bodies if side_of(other) != side)]
            contact = self.view.create_rigid_contact_view(path, filters)
            self.contact_views[path] = (filters, contact)
        for path in PAN:
            filters = [TABLE, STAGE, HEAD, KNOB, *(p for p in PAN if p != path)]
            contact = self.view.create_rigid_contact_view(path, filters)
            self.contact_views[path] = (filters, contact)
        self.index = np.zeros(1, dtype=np.int32)
        self.max_forces = self.robot.get_dof_max_forces().copy()
        self.target = self.robot.get_dof_position_targets()[0].copy()
        self.base = [self.view.create_rigid_body_view(path + "/panda_link0").get_transforms()[0].copy()
                     for path in ARMS]

        # Measurements use optical and grip frames from the loaded scope and pans.
        self.field = point(self.stage, STAGE + "/FieldCenter")
        def pan_point(pan, frame):
            cache = UsdGeom.XformCache()
            matrix, resets = cache.ComputeRelativeTransform(
                self.stage.GetPrimAtPath(pan + "/" + frame), self.stage.GetPrimAtPath(pan)
            )
            if resets:
                raise ValueError(f"Disconnected pan frame {pan}/{frame}")
            return np.array(matrix.ExtractTranslation())

        self.specimen = [pan_point(pan, "SpecimenCenter") for pan in PAN]
        self.pivot = point(self.stage, KNOB + "/RightHandFrame") - point(self.stage, KNOB)
        camera = UsdGeom.Camera.Get(self.stage, HEAD + "/SpecimenCamera")
        depth = Gf.Vec3d(0, 0, -camera.GetFocusDistanceAttr().Get())
        self.focus = np.array(UsdGeom.Xformable(camera).GetLocalTransformation().Transform(depth))
        self.magnification = config["scope"]["magnification"]
        self.incident = self.stage.GetPrimAtPath(SCOPE).GetAttribute("microscopy:incidentLightEnabled")
        self.lighting = [self.stage.GetPrimAtPath(HEAD + f"/IncidentLED_{n}").GetAttribute("inputs:intensity")
                         for n in range(1, 6)]
        self.optics = [camera.GetFocalLengthAttr(), camera.GetHorizontalApertureAttr()]
        for _ in range(round(config["execution"]["settle_s"] / DT)):
            self.step(self.target, np.zeros(18))
        self.initial = self.read()

    def _contacts(self):
        for sensor, (targets, view) in self.contact_views.items():
            forces = view.get_normal_contact_force_matrix(DT)[0]
            for j in np.flatnonzero(np.linalg.norm(forces, axis=1) > .003):
                key = (sensor, targets[j], sensor, targets[j])
                reverse = (targets[j], sensor, targets[j], sensor)
                if reverse not in self.events:
                    self.events[key] = float(np.linalg.norm(forces[j]) * DT)
            residual = np.linalg.norm(view.get_net_contact_forces(DT)[0] - forces.sum(axis=0))
            if side_of(sensor) is not None and residual > .7:
                self.events[(sensor, "unfiltered scene", sensor, "unfiltered scene")] = float(residual * DT)

    def _simulate(self):
        self.events.clear()
        self.physics.simulate(DT, self.clock * DT)
        self.physics.fetch_results()
        self.clock += 1
        self._contacts()

    def step(self, target, velocity, grip_efforts=(0., 0.)):
        target = np.asarray(target, dtype=np.float32).reshape(1, 18)
        velocity = np.asarray(velocity, dtype=np.float32).reshape(1, 18)
        effort = np.zeros((1, 18), dtype=np.float32)
        effort[0, [finger[0] for finger in self.finger]] = grip_efforts
        limit = np.maximum(self.max_forces - np.abs(effort), 0.)
        self.robot.set_dof_max_forces(limit, self.index)
        self.robot.set_dof_actuation_forces(effort, self.index)
        self.robot.set_dof_position_targets(target, self.index)
        self.robot.set_dof_velocity_targets(velocity, self.index)
        self._simulate()
        self.target = target[0].copy()
        return effort[0]

    def pose(self, path):
        return self.body[path].get_transforms()[0].copy()

    def read(self):
        return {
            "q": self.robot.get_dof_positions()[0].copy(),
            "qd": self.robot.get_dof_velocities()[0].copy(),
            "pose": np.stack([self.pose(path) for path in BODY_PATHS]),
            "v": np.stack([self.body[path].get_velocities()[0].copy() for path in BODY_PATHS]),
            "optics": [self.magnification, float(self.incident.Get()),
                       *(attr.Get() for attr in self.lighting), *(attr.Get() for attr in self.optics)],
            "contacts": [(*pair, impulse) for pair, impulse in self.events.items()],
        }

    def publish_transforms(self):
        self.physx.update_transformations(False, True, False, False)

    def close(self):
        self.contact_views.clear()
        self.body.clear()
        self.robot = self.view = None
        self.physics.detach_stage()

