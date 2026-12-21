"""State-driven water rendering; optical estimates, not an indicator calibration.

RTX uses the installed OmniSurface MDL library, with a PreviewSurface fallback.
Opacity cutouts are not a substitute for water transmission. The pink absorption
is an illustrative endpoint color, not a spectrophotometric concentration model.
Reference: NVIDIA OmniSurface Transmission and Specular parameter documentation.
"""
from pxr import UsdShade,Sdf,Gf

CLEAR=(1.,1.,1.)
PALE_PINK=(1.,.55,.76)
SAMPLE_SURFACE_PINK = (1., .76, .87)

def create(stage,path, *, absorption_depth=.05, roughness=.05):
    material=UsdShade.Material.Define(stage,path)
    preview=UsdShade.Shader.Define(stage,path+'/Shader')
    preview.CreateIdAttr('UsdPreviewSurface')
    for name,kind,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*CLEAR)),('opacity',Sdf.ValueTypeNames.Float,.18),('roughness',Sdf.ValueTypeNames.Float,.05),('ior',Sdf.ValueTypeNames.Float,1.333)]:
        preview.CreateInput(name,kind).Set(value)
    preview.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),'surface')
    shader=UsdShade.Shader.Define(stage,path+'/WaterMdl')
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath('OmniSurface/OmniSurfaceBase.mdl'),'mdl')
    shader.SetSourceAssetSubIdentifier('OmniSurfaceBase','mdl')
    inputs=[('diffuse_reflection_weight',Sdf.ValueTypeNames.Float,0.),
        ('enable_specular_transmission',Sdf.ValueTypeNames.Bool,True),
        ('specular_transmission_weight',Sdf.ValueTypeNames.Float,1.),
        ('specular_reflection_ior',Sdf.ValueTypeNames.Float,1.333),
        ('specular_reflection_roughness',Sdf.ValueTypeNames.Float,roughness),
        ('specular_transmission_color',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*CLEAR)),
        ('specular_transmission_scattering_depth',Sdf.ValueTypeNames.Float,absorption_depth),
        ('emission_weight',Sdf.ValueTypeNames.Float,0.)]
    for name,kind,value in inputs:shader.CreateInput(name,kind).Set(value)
    shader.CreateOutput('out',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(),'out')
    return material

def update(stage, path, pink_fraction, *, pink_color=PALE_PINK):
    color = Gf.Vec3f(*(1. - (1. - component) * pink_fraction for component in pink_color))
    UsdShade.Shader(stage.GetPrimAtPath(path+'/Shader')).GetInput('diffuseColor').Set(color)
    UsdShade.Shader(stage.GetPrimAtPath(path+'/WaterMdl')).GetInput('specular_transmission_color').Set(color)
