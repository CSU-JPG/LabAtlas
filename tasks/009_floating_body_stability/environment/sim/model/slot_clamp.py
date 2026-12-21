"""Native shaft, original retainer and sawtooth slot for the H2 MKII."""

from math import atan2, degrees

from pxr import Gf, UsdGeom, UsdPhysics

from .geometry import HEIGHTS, MOUNT_Y, TICK, TRACK_HALF_WIDTHS


class SlotDetent:
    def __init__(self, equipment):
        stage = equipment.GetStage()
        root = equipment.GetPath()
        self.hull = equipment.GetChild("Hull")
        self.shaft = equipment.GetChild("Jockey")
        self.grip = equipment.GetChild("Knob")
        self.slot = UsdPhysics.FixedJoint.Get(stage, root.AppendPath("Joints/Slot"))
        # Historical stages have a disabled fixed joint here. Read it only.
        self.stem_collision = UsdPhysics.CollisionAPI(self.shaft.GetChild("Stem"))

        height = equipment.GetAttribute("lab:jockeyHeight").Get()
        rail = self.hull.GetChild("Sail").GetChild("Collision")
        self.tracks = [self.read_track(row, rail) for row in range(len(HEIGHTS))]
        self.track = min(self.tracks, key=lambda track: abs(track["height_m"] - height))

    def read_track(self, row, rail):
        tooth_heights = [
            point[2] for tooth in rail.GetChildren()
            if tooth.GetName().startswith(f"DetentTooth_{row}_")
            for point in UsdGeom.Mesh(tooth).GetPointsAttr().Get()
        ]
        ceiling = max(point[2] for point in
                      UsdGeom.Mesh(rail.GetChild(f"LeftWeb_{row}")).GetPointsAttr().Get())
        stem = UsdGeom.Cylinder(self.shaft.GetChild("Stem"))
        return {
            "height_m": HEIGHTS[row],
            "bottom_m": min(tooth_heights),
            "tooth_top_m": max(tooth_heights),
            "ceiling_m": ceiling,
            "half_width_m": TRACK_HALF_WIDTHS[row],
            "pitch_m": TICK,
            "mount_y_m": MOUNT_Y,
            "shaft_radius_m": stem.GetRadiusAttr().Get(),
            "shaft_half_length_m": stem.GetHeightAttr().Get() / 2,
            "rail_path": str(rail.GetPath()) + "/",
            "stem_collider": str(stem.GetPath()),
        }

    def measure(self, transforms):
        hull_pose = transforms.GetLocalToWorldTransform(self.hull)
        shaft_pose = transforms.GetLocalToWorldTransform(self.shaft)
        grip_pose = transforms.GetLocalToWorldTransform(self.grip)
        shaft_local = hull_pose.GetInverse().Transform(shaft_pose.ExtractTranslation())
        grip_up = grip_pose.TransformDir(Gf.Vec3d(0, 0, 1))
        local_up = shaft_pose.GetInverse().TransformDir(grip_up)
        return shaft_local, degrees(atan2(local_up[0], local_up[2]))
