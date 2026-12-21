"""Screen folded arm branches using the contact geometry in the task stage."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


class Hull:
    def __init__(self, vertices):
        hull = ConvexHull(vertices)
        self.vertices = vertices[hull.vertices]
        self.planes = np.unique(np.round(hull.equations, 5), axis=0)

    def placed(self, matrix):
        rotation, translation = matrix[:3, :3], matrix[:3, 3]
        vertices = self.vertices @ rotation.T + translation
        normals = self.planes[:, :3] @ rotation.T
        offsets = self.planes[:, 3] - normals @ translation
        return vertices, normals, offsets


def overlaps(a, b, margin=.001):
    av, an, ad = a
    bv, bn, bd = b
    if np.any(av.max(0) + margin < bv.min(0)) or np.any(bv.max(0) + margin < av.min(0)):
        return False
    return ((bv @ an.T + ad).min(0).max() < margin and
            (av @ bn.T + bd).min(0).max() < margin)


class FoldClearance:
    def __init__(self, stage, arm):
        self.arm = arm
        self.cache = UsdGeom.XformCache()
        def shape(path, *, visual=False):
            link = stage.GetPrimAtPath(path)
            if not link:
                return None
            points = []
            for shape in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
                if shape.IsA(UsdGeom.Mesh) and (visual or shape.HasAPI(UsdPhysics.CollisionAPI)):
                    m = np.asarray(self.cache.ComputeRelativeTransform(shape, link)[0])
                    data = np.asarray(UsdGeom.Mesh(shape).GetPointsAttr().Get())
                    points.append(data @ m[:3, :3] + m[3, :3])
            return Hull(np.concatenate(points)) if points else None

        body = arm.prefix
        self.paths = [body + p for p in ("/Hand/robot0_forearm", "/forearm_link", "/upper_arm_link")]
        self.moving = [shape(p) for p in self.paths]
        self.wrist_paths = [body + name for name in ("/wrist_2_link", "/wrist_3_link")]
        self.wrists = [shape(path) for path in self.wrist_paths]
        self.fixed = []
        surface = stage.GetPrimAtPath("/World/Laboratory/BaseInfrastructure/SharedTaskTable/SharedTaskTable_top")
        if surface:
            bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default","render","proxy"]).ComputeWorldBound(surface)
            extent=bbox.ComputeAlignedRange()
            lo,hi=extent.GetMin(),extent.GetMax()
            vertices=np.asarray([(x,y,z) for x in (lo[0],hi[0]) for y in (lo[1],hi[1])
                                 for z in (lo[2]-.012,hi[2]+.006)])
            self.fixed.append(Hull(vertices).placed(np.eye(4)))
        for name in ("SupportRod", "RightSupportRod", "ReleaseSupportRod"):
            path = "/World/Experiment/MaxwellWheel/Stand/" + name
            hull = shape(path, visual=True)
            if hull is not None:
                m = np.asarray(self.cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
                self.fixed.append(hull.placed(m))

    def conflicts(self, q):
        hand, forearm, upper = [h.placed(self.arm.forward(q, {}, p)) if h else None
                                for h, p in zip(self.moving, self.paths)]
        if hand is None or forearm is None or upper is None:
            return False
        if overlaps(hand, forearm) or overlaps(hand, upper):
            return True
        # Links two joints apart can touch when the UR wrist folds under the hand.
        for path, wrist, other in zip(self.wrist_paths, self.wrists, (hand, forearm)):
            if wrist is not None and overlaps(wrist.placed(self.arm.forward(q, {}, path)), other):
                return True
        return any(overlaps(part, case) for part in (hand, forearm, upper) for case in self.fixed)
