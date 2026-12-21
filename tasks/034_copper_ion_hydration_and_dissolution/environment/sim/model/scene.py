import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

SAMPLES = ("S1", "S2")

TUBE = {name: "/World/" + name + "_Tube" for name in SAMPLES}

DRY_CUP = {name: "dry_"+name for name in SAMPLES}

CUP = {name: "/World/" + name + "_WaterCup" for name in SAMPLES}

CUP.update({DRY_CUP[name]: "/World/" + name + "_DryCup" for name in SAMPLES})
POWDER = {name: CUP[DRY_CUP[name]] + "/DryGrains" for name in SAMPLES}

BED = {name: TUBE[name] + "/DrySalt" for name in SAMPLES}

GRAIN_FACES = np.array([[4,0,2],[4,2,1],[4,1,3],[4,3,0],[5,2,0],[5,1,2],[5,3,1],[5,0,3]])

def grain_mesh(stage, path, rgb):
    """Give each visible grain mesh its own dry, opaque RTX material."""
    mesh = UsdGeom.Mesh.Define(stage,path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    color = Gf.Vec3f(*rgb)
    mesh.CreateDisplayColorAttr([color])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "enableFastRefractionShadow", Sdf.ValueTypeNames.Bool
    ).Set(True)
    mat = UsdShade.Material.Define(stage,path+"/SaltMaterial")
    surface = UsdShade.Shader.Define(stage,path+"/SaltMaterial/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(color)
    surface.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.6)
    mat.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface",Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh

