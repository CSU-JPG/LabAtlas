"""Task-only transmission shadow settings for glass vessels and liquids.

Official OmniGlass color/depth/roughness inputs:
https://docs.omniverse.nvidia.com/materials-and-rendering/latest/templates/OmniGlass.html
Glass appearance values below are look-development approximations, not measured
optical calibration. Public assets, geometry, opacity and physics stay unchanged.
"""
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

FLASKS = ('Flask1', 'Flask2', 'Flask3')
GLASS_CONTAINERS = ('Burette', 'Funnel', *FLASKS, 'Beaker1', 'Beaker2', 'Waste')


def apply(stage, metadata):
    report = {'glass': [], 'liquid': [],
              'plastic_exceptions': ['AcidBottle/BaseBottle: PPTranslucent',
                                     'Indicator: MAT_Clear_PP', 'WashBottle: polymer']}
    for name in GLASS_CONTAINERS:
        body = stage.GetPrimAtPath(metadata['objects'][name]['body'])
        # Inherited protection also covers any instance proxies; explicit mesh
        # values below make existing frozen overrides unambiguous.
        UsdGeom.PrimvarsAPI(body).CreatePrimvar('enableFastRefractionShadow',
            Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                continue
            path = str(prim.GetPath())
            if 'TaskLiquid' in path:
                continue
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if not material:
                continue
            shaders = [UsdShade.Shader(p) for p in Usd.PrimRange(material.GetPrim())
                       if p.IsA(UsdShade.Shader) and p.GetAttribute('inputs:glass_ior')]
            if not shaders:
                continue
            if not prim.IsInstanceProxy():
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar('enableFastRefractionShadow',
                    Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
            # The flasks and 250 mL waste beaker use their own optical finishes.
            if name not in (*FLASKS, 'Waste') and prim.GetName() != 'FootOptics':
                for shader in shaders:
                    shader.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1))
                    shader.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(.025)
            value = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance('enableFastRefractionShadow').ComputeFlattened()
            report['glass'].append({'container': name, 'mesh': path,
                                    'material': str(material.GetPath()), 'enabled': bool(value)})
    for name, item in metadata['objects'].items():
        liquid = stage.GetPrimAtPath(item['body']+'/TaskLiquid')
        if liquid:
            # The nested flask and water boundaries otherwise darken the bench
            # through the shallow sample in RTX Real-Time 2.0.
            UsdGeom.PrimvarsAPI(liquid).CreatePrimvar('enableFastRefractionShadow',
                Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(name in (*FLASKS, 'Waste'))
            report['liquid'].append(str(liquid.GetPath()))
    return report
