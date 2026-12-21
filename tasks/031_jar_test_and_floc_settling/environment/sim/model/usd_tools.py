from pxr import Gf, Sdf, UsdShade

def material(stage, path, color, roughness, ior=None, depth=0):
    mat = UsdShade.Material.Define(stage,path)
    base = UsdShade.Shader.Define(stage,path+"/Preview")
    base.CreateIdAttr("UsdPreviewSurface")
    base.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    base.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(base.ConnectableAPI(),"surface")
    if ior:
        base.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(.25)
        shader = UsdShade.Shader.Define(stage,path+"/MDL")
        shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"),"mdl")
        shader.SetSourceAssetSubIdentifier("OmniGlass","mdl")
        for name, kind, value in [
            ("glass_color",Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),
            ("reflection_color",Sdf.ValueTypeNames.Color3f,Gf.Vec3f(1)),
            ("glass_ior",Sdf.ValueTypeNames.Float,ior),
            ("frosting_roughness",Sdf.ValueTypeNames.Float,roughness),
            ("depth",Sdf.ValueTypeNames.Float,depth),
            ("thin_walled",Sdf.ValueTypeNames.Bool,False),
        ]:
            shader.CreateInput(name,kind).Set(value)
        shader.CreateOutput("out",Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(),"out")
    return mat

