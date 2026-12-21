from pxr import Gf,Sdf,UsdShade

BASE="/World/Experiment"
GROUPS=("stirred","still")
DT=1/240
def material(stage,path,color,roughness=.4):
    m=UsdShade.Material.Define(stage,path);s=UsdShade.Shader.Define(stage,path+"/Surface");s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color));s.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(roughness)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),"surface");return m

