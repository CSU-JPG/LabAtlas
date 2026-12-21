import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
from .physical import ROBOTS

def pose_robot_at_start(stage, root, cache, targets):
    """Author the same initial joint pose in USD and PhysX for the first camera frame."""
    links = {}
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parent = joint.GetBody0Rel().GetTargets()
        child = joint.GetBody1Rel().GetTargets()
        if not parent or not child:
            continue
        angle = targets.get(prim.GetName(), 0.)
        drive = UsdPhysics.DriveAPI(prim, "angular")
        if prim.GetName() in targets and drive:
            drive.GetTargetPositionAttr().Set(float(angle))
        for name in prim.GetAppliedSchemas():
            if name.startswith("PhysxMimicJointAPI:"):
                prefix = "physxMimicJoint:" + name.partition(":")[2] + ":"
                reference = prim.GetRelationship(prefix+"referenceJoint").GetTargets()[0].name
                angle = -(prim.GetAttribute(prefix+"gearing").Get()*targets.get(reference, 0.)
                          + prim.GetAttribute(prefix+"offset").Get())
        rotation = Gf.Matrix4d(1.)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
            state.CreatePositionAttr().Set(float(angle))
            state.CreateVelocityAttr().Set(0.)
            local = UsdPhysics.RevoluteJoint(prim)
            axis = Gf.Vec3d(*np.eye(3)["XYZ".index(local.GetAxisAttr().Get())])
            axis = Gf.Rotation(Gf.Quatd(joint.GetLocalRot0Attr().Get())).TransformDir(axis)
            pivot = Gf.Vec3d(joint.GetLocalPos0Attr().Get())
            rotation = (Gf.Matrix4d().SetTranslate(-pivot) *
                        Gf.Matrix4d().SetRotate(Gf.Rotation(axis, float(angle))) *
                        Gf.Matrix4d().SetTranslate(pivot))
        original_parent = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent[0]))
        original_child = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child[0]))
        links[child[0]] = (parent[0], original_child*original_parent.GetInverse()*rotation)

    poses = {}

    def world(path):
        if path not in links:
            # The hand assembler fixes the palm to the tool frame, an Xform
            # nested in link6 rather than an independent rigid body.
            rest = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            ancestor = path.GetParentPath()
            while ancestor.HasPrefix(root.GetPath()):
                if ancestor in links:
                    old = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ancestor))
                    return rest * old.GetInverse() * world(ancestor)
                ancestor = ancestor.GetParentPath()
            return rest
        if path not in poses:
            parent, relative = links[path]
            poses[path] = relative*world(parent)
        return poses[path]

    for path in links:
        world(path)
    for path in sorted(poses, key=lambda p: p.pathElementCount):
        cache.Clear()
        prim = stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        absolute = xf.GetResetXformStack()
        parent = cache.GetLocalToWorldTransform(prim.GetParent())
        xf.MakeMatrixXform().Set(poses[path] if absolute else poses[path]*parent.GetInverse())
        xf.SetResetXformStack(absolute)
    cache.Clear()


def prepare(stage, launch_angles_deg):
    cache=UsdGeom.XformCache()
    for side, root in ROBOTS.items():
        drives={name:angle for name,angle in launch_angles_deg.items() if name.startswith(side)}
        pose_robot_at_start(stage,stage.GetPrimAtPath(root),cache,drives)
    equipment=stage.GetPrimAtPath("/World/Equipment/H2MKII")
    water=cache.GetLocalToWorldTransform(equipment).Transform(Gf.Vec3d(0.,0.,equipment.GetAttribute("lab:waterHeight").Get()))[2]
    keel=cache.GetLocalToWorldTransform(equipment.GetChild("Hull")).ExtractTranslation()[2]
    offset=Gf.Matrix4d().SetTranslate(Gf.Vec3d(0,0,water+.032-keel))
    bodies=[(p,cache.GetLocalToWorldTransform(p)*offset) for p in Usd.PrimRange(equipment) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for p,world in bodies:
        cache.Clear()
        UsdGeom.Xformable(p).MakeMatrixXform().Set(world*cache.GetLocalToWorldTransform(p.GetParent()).GetInverse())

