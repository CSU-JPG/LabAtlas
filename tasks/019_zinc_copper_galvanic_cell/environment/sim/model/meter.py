"""Drive a J0409 pointer and read its physical deflection relative to its case."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


class Meter:
    def __init__(self, stage, path):
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdGeom, UsdPhysics
        self.body = RigidPrim(path + "/Body")
        self.pointer = RigidPrim(path + "/Pointer")
        prim = stage.GetPrimAtPath(path)
        self.divisions = prim.GetAttribute("meter:divisionsPerSide").Get()
        self.half_sweep = prim.GetAttribute("meter:halfSweepDegrees").Get()
        self.joint = UsdPhysics.RevoluteJoint.Get(stage,path + "/Movement")
        self.drive = UsdPhysics.DriveAPI(self.joint.GetPrim(), "angular")
        frame = self.joint.GetLocalRot0Attr().Get()
        self.bearing = Rotation.from_quat([*frame.GetImaginary(), frame.GetReal()])
        tip = UsdGeom.Xformable(stage.GetPrimAtPath(path + "/Pointer/Tip"))
        self.tip = np.array(tip.GetLocalTransformation().ExtractTranslation())

    def command_divisions(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Non-finite meter input")
        angle = float(np.clip(value, -self.divisions, self.divisions)) * self.half_sweep / self.divisions
        self.drive.GetTargetPositionAttr().Set(angle)

    @staticmethod
    def _pose(view):
        p, q = view.get_world_poses()
        return p.numpy()[0].astype(float), Rotation.from_quat(np.roll(q.numpy()[0], -1))

    def read(self):
        _, base_rotation = self._pose(self.body)
        origin, pointer_rotation = self._pose(self.pointer)
        direction = (self.bearing.inv() * base_rotation.inv() * pointer_rotation).apply([0.,0.,1.])
        angle = math.degrees(math.atan2(direction[0],direction[2]))
        return dict(angle_deg=angle, divisions=angle*self.divisions/self.half_sweep,
                    axis_world_m=origin.tolist(), tip_world_m=(origin+pointer_rotation.apply(self.tip)).tolist())

