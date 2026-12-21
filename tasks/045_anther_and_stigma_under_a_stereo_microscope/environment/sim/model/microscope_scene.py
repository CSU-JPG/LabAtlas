from pxr import Gf, Sdf, UsdGeom, UsdLux

SCOPE = "/World/Instruments/Microscope"

DISPLAY = "/World/Instruments/Display"

CAMERAS = (SCOPE + "/Head/SpecimenCamera", SCOPE + "/Head/SpecimenCameraRight")

MONITOR_SURFACE = DISPLAY + "/MonitorSurface"

TEXTURE_INPUT = MONITOR_SURFACE + "/Surface/FieldImage.inputs:file"

def set_incident_light(stage, root, scope, enabled):
    intensity = scope["incident_led_intensity"] if enabled else 0.0
    prim = stage.GetPrimAtPath(root)
    prim.CreateAttribute("microscopy:incidentLightEnabled", Sdf.ValueTypeNames.Bool).Set(enabled)
    for index in range(1, 6):
        emitter = UsdLux.DiskLight.Get(stage, root + f"/Head/IncidentLED_{index}")
        if not emitter:
            raise RuntimeError(f"Missing upper illuminator LED {index}")
        emitter.CreateIntensityAttr(intensity)


CABLE = "/World/Instruments/CameraCable"

HEAD = SCOPE + "/Head"

SOURCE_RELIEF = HEAD + "/HDMI_StrainRelief"

def update_monitor_cable(stage, head_pose=None):
    """Evaluate the unhandled flexible lead from its real endpoints.

    head_pose is the measured PhysX world pose (xyz, xyzw), if simulating
    without USD pose writeback. The moulded plug remains a child of the head.
    """
    cable = UsdGeom.BasisCurves.Get(stage, CABLE)
    relief = stage.GetPrimAtPath(SOURCE_RELIEF)
    if not relief:
        return
    local = UsdGeom.Xformable(relief).GetLocalTransformation().ExtractTranslation()
    if head_pose is None:
        pose = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(HEAD))
    else:
        pose = Gf.Matrix4d().SetRotate(Gf.Quatd(float(head_pose[6]), Gf.Vec3d(*map(float, head_pose[3:6]))))
        pose.SetTranslateOnly(Gf.Vec3d(*map(float, head_pose[:3])))
    start = pose.Transform(local)
    direction = pose.TransformDir(Gf.Vec3d(1, 0, 0))
    fixed = cable.GetPrim().GetAttribute("cable:fixedPoints").Get()
    bench = Gf.Vec3d(fixed[0])
    lead = start + .020 * direction
    # An outward loop supplies slack as the head approaches its lower stop;
    # its control points stay outside the knob and above the worktop.
    drop = max(.0, lead[2] - bench[2])
    slack = max(.010, .056 - .23 * drop)
    turn = .67 * lead + .33 * bench + Gf.Vec3d(slack, .015, .003)
    fall = .28 * lead + .72 * bench + Gf.Vec3d(.65 * slack, .029, .000)
    cable.CreatePointsAttr().Set([start, start, start, lead, turn, fall, *fixed])

