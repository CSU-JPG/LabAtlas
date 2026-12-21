"""Conservative stream clearance against the actual SO-101 geometry."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import ARM, FIXED_PAD, HAND, MOVING, MOVING_PAD


def _box_gap(low, high, a, b):
    return np.linalg.norm(np.maximum(
        0., np.maximum(low-np.maximum(a,b), np.minimum(a,b)-high)), axis=-1)


class SurfaceBounds:
    """A local collection of face bounds for a non-convex visual mesh."""

    def __init__(self, prim, body, transforms):
        from pxr import UsdGeom
        mesh = UsdGeom.Mesh(prim)
        matrix, _ = transforms.ComputeRelativeTransform(prim, body)
        xform = np.asarray(matrix)
        points = np.asarray(mesh.GetPointsAttr().Get(),dtype=float)@xform[:3,:3]+xform[3,:3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        offsets = np.r_[0,np.cumsum(counts)[:-1]]
        used = points[faces]
        low = np.minimum.reduceat(used, offsets, axis=0)
        high = np.maximum.reduceat(used, offsets, axis=0)
        tile = np.floor((low+high)/.008).astype(int)
        _, index = np.unique(tile, axis=0, return_inverse=True)
        order = np.argsort(index)
        self.low, self.high = low[order], high[order]
        self.start = np.r_[0,np.flatnonzero(np.diff(index[order]))+1]
        self.stop = np.r_[self.start[1:],len(order)]
        self.tile_low = np.minimum.reduceat(self.low, self.start, axis=0)
        self.tile_high = np.maximum.reduceat(self.high, self.start, axis=0)

    def closest_box(self,a,b):
        estimates = _box_gap(self.tile_low,self.tile_high,a,b)
        best = math.inf
        for i in np.argsort(estimates):
            if estimates[i] > best:
                break
            start,stop = self.start[i],self.stop[i]
            values = _box_gap(self.low[start:stop],self.high[start:stop],a,b)
            k = int(np.argmin(values))
            if values[k] < best:
                best,chosen = float(values[k]),start+k
        return best,self.low[chosen],self.high[chosen]


class RobotGeometry:
    def __init__(self, stage, simulation):
        from pxr import Usd, UsdGeom, UsdPhysics

        prims = list(Usd.PrimRange(stage.GetPrimAtPath(ARM)))
        bodies = {str(p.GetPath()): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        view = simulation.get_physics_simulation_view().create_rigid_body_view(sorted(bodies))
        self.view = view
        self.paths = list(view.prim_paths)
        if set(self.paths) != set(bodies) or not view.check():
            raise RuntimeError("Could not bind the live SO-101 links")
        self.hand = self.paths.index(HAND)
        self.moving = self.paths.index(MOVING)
        self.bodies = set(bodies)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
        self.part_names, indices, bounds = [], [], []
        self.surface_bounds = {}
        xforms = UsdGeom.XformCache()
        for p in prims:
            if not p.IsA(UsdGeom.Gprim):
                continue
            collision = p.HasAPI(UsdPhysics.CollisionAPI)
            visible = (UsdGeom.Imageable(p).ComputeVisibility() != "invisible"
                       and UsdGeom.Imageable(p).ComputePurpose() in ("default", "render"))
            if not (collision or visible):
                continue
            body = p.GetParent()
            while body and str(body.GetPath()) not in bodies:
                body = body.GetParent()
            if not body:
                continue
            box = cache.ComputeRelativeBound(p, body).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            if visible and not collision and p.IsA(UsdGeom.Mesh):
                self.surface_bounds[len(indices)] = SurfaceBounds(p,body,xforms)
            indices.append(self.paths.index(str(body.GetPath())))
            bounds.append([list(box.GetMin()), list(box.GetMax())])
            self.part_names.append(str(p.GetPath()))
        self.indices = np.asarray(indices)
        self.lo, self.hi = np.asarray(bounds).transpose(1, 0, 2)
        self.center = (self.hi+self.lo)/2.
        self.half = (self.hi-self.lo)/2.
        self.radius = np.linalg.norm(np.maximum(np.abs(self.lo), np.abs(self.hi)), axis=1)
        self.tick = None

    def read(self, tick):
        if self.tick == tick:
            return
        x = self.view.get_transforms().numpy().astype(float)
        p, r = x[:, :3], Rotation.from_quat(x[:,3:])
        self.motion = np.zeros(len(self.indices))
        if self.tick == tick-1:
            translation = np.linalg.norm(p-self.p, axis=1)
            angle = (r*self.r.inv()).magnitude()
            self.motion = translation[self.indices]+angle[self.indices]*self.radius
        self.p, self.r, self.tick = p, r, tick
        self.inv_parts = r[self.indices].inv()

    def spout(self, tick, radial, up):
        self.read(tick)
        fixed = self.p[self.hand]+self.r[self.hand].apply(FIXED_PAD)
        mobile = self.p[self.moving]+self.r[self.moving].apply(MOVING_PAD)
        axis = mobile - fixed
        projected = axis - (axis@up)*up
        angle = math.degrees(math.atan2(np.linalg.norm(np.cross(radial, projected)),
                                        abs(radial@projected)))
        return angle, fixed.tolist(), mobile.tolist()

    def clearance(self, tick, start, end, radius):
        self.read(tick)
        p = self.p[self.indices]
        a = self.inv_parts.apply(start-p)
        b = self.inv_parts.apply(end-p)
        # Collision shapes use their complete bounds, including interiors.
        # Refine concave visual meshes with their face bounds so an empty
        # space between a fingertip and camera bracket remains measurable.
        coarse = _box_gap(self.lo,self.hi,a,b)-radius-self.motion
        best = math.inf
        for index in np.argsort(coarse):
            if coarse[index] >= best:
                break
            low,high = self.lo[index],self.hi[index]
            margin = coarse[index]
            fine = self.surface_bounds.get(index)
            if fine is not None:
                distance,low,high = fine.closest_box(a[index],b[index])
                margin = distance-radius-self.motion[index]
            if margin < best:
                best = margin
                witness = {
                    "tick": tick, "part": self.part_names[index], "clearance_m": float(best),
                    "segment_local_m": [a[index].tolist(), b[index].tolist()],
                    "bounds_local_m": [low.tolist(), high.tolist()],
                    "motion_m": float(self.motion[index]),
                    "bounding_geometry": "visual_face" if fine else "collision_or_primitive_box",
                }
        return witness
