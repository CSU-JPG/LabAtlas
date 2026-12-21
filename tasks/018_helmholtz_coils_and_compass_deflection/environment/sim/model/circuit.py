"""Helmholtz current and damped compass response."""
import math

import numpy as np
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

APPARATUS = "/World/Apparatus"

class CoilCircuit:
    def __init__(self, stage, settings):
        self.settings = settings
        cache = UsdGeom.XformCache()
        case = stage.GetPrimAtPath(APPARATUS + "/Compass")
        needle = case.GetChild("Needle")
        case_inverse = cache.GetLocalToWorldTransform(case).GetInverse()
        needle_pivot = cache.GetLocalToWorldTransform(needle).ExtractTranslation()
        self.pivot_in_case = np.array(case_inverse.Transform(needle_pivot))
        self.needle = UsdGeom.Xformable(needle).AddRotateZOp()
        apparatus = stage.GetPrimAtPath(APPARATUS)
        frame = np.asarray(cache.GetLocalToWorldTransform(apparatus))
        centres = np.asarray([
            cache.GetLocalToWorldTransform(apparatus.GetChild(name)).ExtractTranslation()
            for name in ("EnamelWindingPack", "EnamelWindingPack_001")
        ])
        samples = 64
        angles = np.arange(samples) * (2 * math.pi / samples)
        radius = settings["coil_radius_m"]
        ring = radius * (np.cos(angles)[:, None] * frame[1, :3] + np.sin(angles)[:, None] * frame[2, :3])
        self.windings = (centres[:, None, :] + ring).reshape(-1, 3)
        tangent = radius * (-np.sin(angles)[:, None] * frame[1, :3] + np.cos(angles)[:, None] * frame[2, :3])
        self.winding_steps = np.tile(tangent, (len(centres), 1)) * (2 * math.pi / samples)
        # The finite winding pack avoids a filament singularity if a test
        # deliberately puts the compass against the winding.
        self.min_winding_distance_m = radius * .02
        self.displays = [UsdGeom.Imageable(stage.GetPrimAtPath(APPARATUS+"/AngledPanel/Display"+key))
                         for key in ("Idle","Active")]
        self.display = None
        self.theta = self.omega = self.current = 0.
        self.field_per_amp = (4/5)**1.5 * 4*math.pi*1e-7 * settings["turns_per_coil"]/settings["coil_radius_m"]
        self.earth = settings["earth_uT"]*1e-6

    def field_at(self, point):
        displacement = point - self.windings
        distance = np.maximum(np.linalg.norm(displacement, axis=1), self.min_winding_distance_m)
        elements = np.cross(self.winding_steps, displacement) / distance[:, None] ** 3
        return 1e-7 * self.settings["turns_per_coil"] * self.current * elements.sum(axis=0)

    def step(self, dt, lever_angle, compass_quat, compass_position):
        on = abs(lever_angle)>math.radians(16.)
        target = math.copysign(self.settings["current_a"],lever_angle) if on else 0.
        self.current += (target-self.current)*-math.expm1(-dt/.035)
        # Magnetic torque about the pivot, with viscous damping. The cover prevents contact.
        case_rotation = Rotation.from_quat(compass_quat)
        pivot = compass_position + case_rotation.apply(self.pivot_in_case)
        east, north, _ = self.field_at(pivot) / self.earth
        torque = east * math.cos(self.theta) - (1. + north) * math.sin(self.theta)
        self.omega += (28 * torque - 9 * self.omega) * dt
        self.theta += self.omega * dt
        north = case_rotation.inv().apply([math.sin(self.theta),math.cos(self.theta),0.])
        angle=math.degrees(math.atan2(-north[0],north[1]))
        if self.needle.Get()!=angle:
            self.needle.Set(angle)
        if on!=self.display:
            self.displays[on].MakeVisible()
            self.displays[not on].MakeInvisible()
            self.display=on
