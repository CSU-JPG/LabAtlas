"""Check the spout direction and the modeled jet against live robot geometry."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import ARM, FINGERS


MINIMUM_SIDE_ANGLE_DEG = 80.


def _segment_box_distance(start, end, lower, upper):
    direction = end - start
    moving = direction != 0.
    planes = np.stack((lower, upper))
    crossings = ((planes[:, moving] - start[moving]) / direction[moving]).ravel()
    cuts = np.sort(np.r_[0., crossings[(0. < crossings) & (crossings < 1.)], 1.])
    best = math.inf
    # Between slab boundaries the active box faces are constant, so the
    # squared distance is a single quadratic in the segment parameter.
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        sample = start + (.5 * (lo + hi)) * direction
        outside = (sample < lower) | (sample > upper)
        if not outside.any():
            return 0.
        delta = direction[outside]
        offset = (start - np.clip(sample, lower, upper))[outside]
        speed_squared = np.dot(delta, delta)
        closest = np.clip(-np.dot(offset, delta) / speed_squared, lo, hi) if speed_squared else lo
        point = start + closest * direction
        gap = point - np.clip(point, lower, upper)
        best = min(best, float(np.dot(gap, gap)))
    return math.sqrt(best)


class PourGeometry:
    def __init__(self, stage, body_paths):
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Usd, UsdGeom

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        bounds = {path: [] for path in body_paths}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ARM)):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            if UsdGeom.Imageable(prim).ComputePurpose() not in ("default", "render"):
                continue
            body = prim.GetParent()
            while body.GetPath().pathString not in bounds and body.GetPath().pathString != ARM:
                body = body.GetParent()
            path = body.GetPath().pathString
            if path == ARM:
                raise RuntimeError(f"Robot mesh has no tracked link: {prim.GetPath()}")
            box = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
            if not box.IsEmpty():
                bounds[path].append([list(box.GetMin()), list(box.GetMax())])

        for path, boxes in bounds.items():
            if not boxes:
                raise RuntimeError(f"Tracked robot link has no visual geometry: {path}")
        # Bind a read-only tensor view. Applying rigid-body schemas to
        # already-simulating arm links would rebuild their PhysX shapes.
        physics = SimulationManager.get_physics_simulation_view()
        self.bodies = physics.create_rigid_body_view(sorted(bounds))
        self.paths = list(self.bodies.prim_paths)
        if set(self.paths) != set(bounds) or not self.bodies.check():
            raise RuntimeError(f"Could not observe all robot links: {self.paths}")
        self.finger_indices = [self.paths.index(path) for path in FINGERS]
        self.lower = np.array([np.min(np.array(bounds[path])[:, 0], axis=0) for path in self.paths])
        self.upper = np.array([np.max(np.array(bounds[path])[:, 1], axis=0) for path in self.paths])
        self.link_radius = np.linalg.norm(np.maximum(np.abs(self.lower), np.abs(self.upper)), axis=1)
        self.tick = None

    def read(self, tick):
        if self.tick == tick:
            return
        transforms = self.bodies.get_transforms().numpy().astype(float)
        positions = transforms[:, :3]
        rotations = Rotation.from_quat(transforms[:, 3:])
        inverse = rotations.inv()
        self.motion = np.zeros(len(self.paths))
        if self.tick == tick - 1:
            delta = np.linalg.norm(positions-self.positions, axis=1)
            turn = (rotations * self.inverse).magnitude()
            self.motion = delta + self.link_radius * turn
        self.positions, self.inverse, self.tick = positions, inverse, tick

    def spout_direction(self, tick, radial, cup_up):
        self.read(tick)
        fingers = self.positions[self.finger_indices]
        axis = fingers[1] - fingers[0]
        projected = axis - np.dot(axis, cup_up) * cup_up
        angle = math.degrees(math.atan2(np.linalg.norm(np.cross(radial, projected)),
                                       abs(np.dot(radial, projected))))
        return {
            "spout_jaw_angle_deg": angle,
            "spout_world_axis": radial.tolist(),
            "cup_world_axis": cup_up.tolist(),
            "finger_centers_world_m": fingers.tolist(),
        }

    def segment_clearance(self, tick, start, end, radius):
        self.read(tick)
        a = self.inverse.apply(start-self.positions)
        b = self.inverse.apply(end-self.positions)
        # Use segment AABBs only to rule out links that cannot be closest.
        gap = np.maximum(np.maximum(self.lower-np.maximum(a, b),
                                    np.minimum(a, b)-self.upper), 0.)
        allowances = radius + self.motion
        lower_bounds = np.linalg.norm(gap, axis=1) - allowances
        clearance = math.inf
        for candidate in np.argsort(lower_bounds):
            if lower_bounds[candidate] >= clearance:
                break
            distance = _segment_box_distance(a[candidate], b[candidate],
                                             self.lower[candidate], self.upper[candidate])
            margin = distance - allowances[candidate]
            if margin < clearance:
                index, clearance = int(candidate), margin
        return {
            "tick": tick, "link": self.paths[index], "clearance_m": float(clearance),
            "segment_local_m": [a[index].tolist(), b[index].tolist()],
            "bounds_local_m": [self.lower[index].tolist(), self.upper[index].tolist()],
            "link_motion_m": float(self.motion[index]),
        }
