"""Native pH meter digits and simple material authoring."""

from pxr import Gf, Sdf, UsdGeom, UsdShade

BASE = "/World/Experiment"

def material(stage, path, color, metallic=0, roughness=0.4):
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + '/Surface')
    s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
    s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'surface')
    return m


def update_display(stage, value):
    lit = ['012345', '12', '01643', '01263', '1256', '05263', '054326', '012', '0123456', '012563']
    digits = f'{value:.2f}'.replace('.', '')[-3:]
    for d, char in enumerate(digits):
        for s in range(7):
            UsdGeom.Imageable(stage.GetPrimAtPath(BASE + f'/ElectrodeHolder/LiveDisplay/D{d}S{s}')).GetVisibilityAttr().Set('inherited' if str(s) in lit[int(char)] else 'invisible')
