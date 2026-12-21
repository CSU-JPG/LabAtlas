from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

BASE = '/World/Experiment'

ROOTS = {name: BASE+'/'+name for name in ('Centrifuge','Rack','Balance',
    'PipettorSet','SampleBottle','WashBottle','WasteTube','WeighingSupport','Tube1','Tube2')}

def apply_soft_glass_material(prim):
    """Task-layer soft contact appearance, including glass face subsets.

    Official OmniGlass inputs; matches the approved titration appearance.
    Shared assets, liquids, IOR, geometry and lighting remain unchanged.
    """
    for part in Usd.PrimRange(prim):
        if not (part.IsA(UsdGeom.Mesh) or part.IsA(UsdGeom.Subset)):
            continue
        material = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()[0]
        if not material:
            continue
        for shader_prim in Usd.PrimRange(material.GetPrim()):
            if not shader_prim.IsA(UsdShade.Shader) or not shader_prim.GetAttribute('inputs:glass_ior'):
                continue
            shader = UsdShade.Shader(shader_prim)
            shader.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.97, .985, .98))
            shader.CreateInput('depth', Sdf.ValueTypeNames.Float).Set(.0015)
            roughness = .16 if material.GetPrim().GetName() == 'BorosilicateFootOptics' else .025
            shader.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(roughness)

def apply_refraction_shadow_flags(stage):
    """Keep fast refraction shadows on task glass shells, not their contents."""
    glass_meshes = (
        ROOTS['WasteTube']+'/Visuals/SM_TestTube_18x150mm/TestTube_ContinuousGlass',
        ROOTS['WeighingSupport']+'/Visuals/SM_Beaker_Glass/BeakerClosedShell',
    )
    for path in glass_meshes:
        prim=stage.GetPrimAtPath(path)
        if prim and prim.IsA(UsdGeom.Mesh):
            apply_soft_glass_material(prim)
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                'enableFastRefractionShadow',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(True)
    root=stage.GetPrimAtPath(BASE)
    if root:
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh) and prim.GetName()=='MaterialFill':
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    'enableFastRefractionShadow',Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(False)
