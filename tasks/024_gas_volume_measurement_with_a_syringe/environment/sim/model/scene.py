from pxr import Gf, UsdGeom

ROOT = "/World/DualArmRobot"

ANCHOR = ROOT + "/BaseAnchor"

ARM = ROOT + "/RightArm"

LEFT = ROOT + "/LeftArm"

PALM_PATH = ARM + "/Hand/palm_link"

LEFT_PALM = LEFT + "/Hand/palm_link"

APPARATUS = "/World/Apparatus"

def set_world_frame(prim, matrix: Gf.Matrix4d):
    parent = prim.GetParent()
    world_parent = UsdGeom.XformCache().GetLocalToWorldTransform(parent) if parent and parent.IsValid() else Gf.Matrix4d(1.0)
    local = matrix * world_parent.GetInverse()
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(local)

