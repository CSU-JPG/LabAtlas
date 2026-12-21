"""PhysX suspension and instrument-state sampling."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

PATH = "/World/Barton"


def read_spec(asset):
    source = asset
    spec = importlib.util.spec_from_file_location("barton_layout", source / "layout.py")
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)
    values = yaml.safe_load((source / "spec.yaml").read_text())
    return values, np.asarray(layout.suspension(values))


class Pendulums:
    def __init__(self, svi, asset):
        self.spec, _ = read_spec(asset)
        self.names = [p["id"] for p in self.spec["pendulums"]]
        self.lengths = np.array([p["length_m"] for p in self.spec["pendulums"]])
        self.bodies = [svi.create_rigid_body_view(f"{PATH}/{name}") for name in self.names]
        self.cables = [svi.create_rigid_body_view(f"{PATH}/Cable{i:02d}") for i in range(len(self.names))]
        self.offset = np.asarray(self.read_cable_offsets(asset))
        self.driver = self.names.index("Driver")
        self.read()

    def read_cable_offsets(self, asset):
        _, points = read_spec(asset)
        return (points[1:-1] - points[:-2]) / 2

    def read(self):
        from scipy.spatial.transform import Rotation
        frames = np.vstack([body.get_transforms()[0] for body in self.bodies])
        rope = np.vstack([cable.get_transforms()[0] for cable in self.cables])
        self.pivots = rope[:,:3] + Rotation.from_quat(rope[:,3:]).apply(self.offset)
        self.centers = frames[:,:3] + Rotation.from_quat(frames[:,3:]).apply(
            np.column_stack((np.zeros((len(self.lengths),2)), -self.lengths)))
        self.rotation = Rotation.from_quat(frames[:,3:])
        self.velocity = np.vstack([body.get_velocities()[0] for body in self.bodies])
        relative = self.centers - self.pivots
        self.angles = np.arctan2(relative[:,1],-relative[:,2])
        self.out_of_plane = relative[:,0]


