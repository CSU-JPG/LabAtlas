"""Closed water mesh and a damped shallow-water surface for the floating body."""

import numpy as np

from .geometry import HULL, TANK, WALL, WATER, rectangle


def perimeter(corners, samples):
    fraction = np.arange(samples)[:, None] / samples
    return np.concatenate([start + fraction * (end - start)
                           for start, end in zip(corners, np.roll(corners, -1, axis=0))])


class LiquidSurface:
    def __init__(self):
        self.samples = 18
        self.bands = 6
        width, length = TANK[0] - 2 * WALL - 0.0006, TANK[1] - 2 * WALL - 0.0006
        self.size = np.array((width, length))
        self.outer = perimeter(np.array(rectangle(width / 2, length / 2, WATER)), self.samples)
        self.hull = perimeter(np.array(rectangle(HULL[0] / 2 + 0.0002, HULL[1] / 2 + 0.0002, 0)), self.samples)
        self.radial = np.linspace(0, 1, self.bands)[:, None, None]
        wave_number = np.pi / self.size
        self.omega = np.sqrt(9.81 * wave_number * np.tanh(WATER * wave_number))
        self.amplitude = np.zeros(2)
        self.speed = np.zeros(2)
        n = len(self.outer)
        self.top_faces = [(band * n + i, band * n + (i + 1) % n,
                           (band + 1) * n + (i + 1) % n, (band + 1) * n + i)
                          for band in range(self.bands - 1) for i in range(n)]
        inner, bottom, keel = (self.bands - 1) * n, self.bands * n, (self.bands + 1) * n
        sides = [(j, i, bottom + i, bottom + j) for i, j in self._edges(n)]
        wet_hull = [(inner + i, inner + j, keel + j, keel + i) for i, j in self._edges(n)]
        self.faces = self.top_faces + sides + wet_hull + [
            tuple(range(bottom + n - 1, bottom - 1, -1)), tuple(range(keel, keel + n))]
        quads = np.array(self.top_faces)
        self.triangles = np.concatenate((quads[:, (0, 1, 2)], quads[:, (0, 2, 3)]))

    @staticmethod
    def _edges(n):
        return [(i, (i + 1) % n) for i in range(n)]

    def advance(self, spin, dt):
        """Drive the first two standing modes with the measured hull motion."""
        forcing = 0.15 * np.array((spin[1], -spin[0]))
        self.speed += dt * (forcing - self.omega**2 * self.amplitude - 0.64 * self.omega * self.speed)
        self.amplitude += dt * self.speed

    def points(self, hull_origin, hull_axes):
        keel = self.hull @ hull_axes + hull_origin
        up = hull_axes[2]
        immersed = np.clip((WATER - keel[:, 2]) / max(up[2], 0.05), 0, HULL[2])
        inner = keel + immersed[:, None] * up
        limit = self.size / 2
        inside = np.all((inner[:, :2].min(axis=0) < limit) &
                        (inner[:, :2].max(axis=0) > -limit))
        hull_in_water = inside and np.any(immersed > 0.)
        if not hull_in_water:
            # Close the water surface when the hull does not create a hole.
            inner = self.outer.copy()
            inner[:, :2] *= .2
            keel = inner.copy()
            keel[:, :2] *= .5
        else:
            inner[:, :2] = np.clip(inner[:, :2], -limit, limit)
            keel[:, :2] = np.clip(keel[:, :2], -limit, limit)
        top = (self.outer + (inner - self.outer) * self.radial).reshape(-1, 3)
        # Area-weighted removal of the zero mode keeps the disturbed surface at
        # the same volume as its undisturbed plane for the same hull position.
        height = np.cos(np.pi * (top[:, :2] / self.size + 0.5)) @ self.amplitude
        tri = top[self.triangles, :2]
        ab, ac = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        areas = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) / 2
        height -= np.average(height[self.triangles].mean(axis=1), weights=areas)
        top[:, 2] = WATER + height
        if not hull_in_water:
            keel[:, 2] = top[-len(self.outer):, 2]
        bottom = self.outer.copy()
        bottom[:, 2] = 0.00025
        return np.concatenate((top, bottom, keel)), height


def add_water(stage, path, hull_origin, hull_axes):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    liquid = LiquidSurface()
    points, _ = liquid.points(hull_origin, hull_axes)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr().Set([len(face) for face in liquid.faces])
    mesh.CreateFaceVertexIndicesAttr().Set([i for face in liquid.faces for i in face])
    mesh.CreateExtentAttr().Set([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])

    material = UsdShade.Material.Define(stage, path + '/ClearWater')
    glass = UsdShade.Shader.Define(stage, path + '/ClearWater/OmniGlass')
    glass.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'), 'mdl')
    glass.SetSourceAssetSubIdentifier('OmniGlass', 'mdl')
    glass.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
    glass.CreateInput('glass_ior', Sdf.ValueTypeNames.Float).Set(1.333)
    glass.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(0.025)
    glass.CreateInput('thin_walled', Sdf.ValueTypeNames.Bool).Set(False)
    glass.CreateOutput('out', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(glass.ConnectableAPI(), 'out')

    fallback = UsdShade.Shader.Define(stage, path + '/ClearWater/PreviewSurface')
    fallback.CreateIdAttr('UsdPreviewSurface')
    fallback.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.98, 0.98, 0.98))
    fallback.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.08)
    fallback.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(0.13)
    fallback.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.333)
    fallback.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(fallback.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh
