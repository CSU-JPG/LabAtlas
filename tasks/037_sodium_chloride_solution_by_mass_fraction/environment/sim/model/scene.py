import numpy as np

from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

LAB = "/World/Laboratory"

PED = "/World/Pedestal"

TOOLS = "/World/Equipment"

SCALE = TOOLS + "/scale"

BOAT = TOOLS + "/boat"

PAN = SCALE + "/Base"

TARE = SCALE + "/TareButton"

BEAKERS = ("water", "stock", "diluted")

CYLINDERS = ("cylinder_water", "cylinder_stock")

BOTTLES = ("bottle6", "bottle3")

STOPPERS = ("stopper6", "stopper3")

SALT_BOTTLE = "salt_stock"

SALT_STOPPER = "salt_stock_stopper"

SALT_SEAT_Z = .123

BODIES = ({n: TOOLS + "/" + n + "/Body" for n in BEAKERS+("rod_holder",)}
          | {n: TOOLS + "/" + n for n in CYLINDERS+BOTTLES+STOPPERS+("rod","spoon",SALT_BOTTLE,SALT_STOPPER)}
          | {"boat": BOAT+"/Parts/Boat","tare":TARE,"pan":PAN})

def material(stage, path, color, roughness=.34):
    m = UsdShade.Material.Define(stage,path)
    shader = UsdShade.Shader.Define(stage,path+"/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    m.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return m

def mesh(stage, path, points, faces, mat=None):
    g = UsdGeom.Mesh.Define(stage,path)
    g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    g.CreateDoubleSidedAttr(True)
    g.CreatePointsAttr(points)
    g.CreateFaceVertexCountsAttr([len(f) for f in faces])
    g.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    vertices = np.asarray(points)
    g.CreateExtentAttr([Gf.Vec3f(*vertices.min(axis=0)),Gf.Vec3f(*vertices.max(axis=0))])
    if mat:
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
    return g

