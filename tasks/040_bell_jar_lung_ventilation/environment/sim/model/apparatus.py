"""Placement and pressure-response geometry for the bell jar."""
import math

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

ROOT = "/World/Apparatus"
BELL = ROOT + "/Bell"
LOOP = ROOT + "/Loop"


def place(stage, asset_file, position, table_supported=False):
    assembly = UsdGeom.Xform.Define(stage, ROOT)
    assembly.GetPrim().GetReferences().AddReference(str(asset_file))
    assembly.AddTranslateOp().Set(Gf.Vec3d(*position))
    assert stage.GetPrimAtPath(BELL) and stage.GetPrimAtPath(LOOP)
    if table_supported:
        loop = UsdGeom.Xformable(stage.GetPrimAtPath(LOOP))
        loop.AddTranslateOp().Set(Gf.Vec3d(0, 0, .043))
    return UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(assembly.GetPrim()).ComputeAlignedRange()


def world_sample(stage):
    cache = UsdGeom.XformCache()
    bell = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(BELL))
    loop = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LOOP))
    offset = (loop * bell.GetInverse()).ExtractTranslation()
    return np.asarray(bell).T.copy(), float(-offset[2])


class Breathing:
    """First-order compliance/conductance response to measured diaphragm travel."""

    def __init__(self, stage, stroke):
        self.stroke = stroke
        self.inflation = 0.0
        self.targets = {}
        for name in ("Diaphragm", "LungLeft", "LungRight"):
            parent = stage.GetPrimAtPath(f"{BELL}/Visual/{name}")
            mesh = next(UsdGeom.Mesh(prim) for prim in Usd.PrimRange(parent) if prim.IsA(UsdGeom.Mesh))
            blend = UsdSkel.BindingAPI(mesh.GetPrim()).GetBlendShapeTargetsRel().GetTargets()
            assert len(blend) == 1, (name, blend)
            shape = UsdSkel.BlendShape.Get(stage, blend[0])
            basis = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
            offset = np.array(shape.GetOffsetsAttr().Get(), dtype=np.float32)
            indices = shape.GetPointIndicesAttr().Get()
            if indices is not None and len(indices):
                full_offset = np.zeros_like(basis)
                full_offset[np.asarray(indices)] = offset
                offset = full_offset
            assert offset.shape == basis.shape
            self.targets[name] = (mesh.GetPointsAttr(), basis, offset)

    def advance(self, travel, dt):
        displacement = travel / self.stroke
        target = np.clip(displacement, 0., 1.)
        rate = -math.expm1(-dt / .26)
        self.inflation += (target - self.inflation) * rate
        return self.inflation

    def refresh_meshes(self, travel):
        for name, (attr, basis, offset) in self.targets.items():
            level = travel / self.stroke if name == "Diaphragm" else self.inflation
            points = basis + offset * level
            attr.Set(Vt.Vec3fArray.FromNumpy(points))
            mesh = UsdGeom.Mesh(attr.GetPrim())
            mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(
                np.stack((points.min(axis=0), points.max(axis=0)))))

