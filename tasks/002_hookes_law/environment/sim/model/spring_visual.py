"""Render-only helix pitch from measured pan position; wire diameter is conserved."""
from pathlib import Path
import importlib.util
from pxr import Usd,UsdGeom,Gf,Vt
_module=importlib.util.spec_from_file_location("_hooke_helix",Path(__file__).with_name("helix_geometry.py"))
_geometry=importlib.util.module_from_spec(_module);_module.loader.exec_module(_geometry)

def update_spring_visual(stage,root_path,tray_local_z):
    root=stage.GetPrimAtPath(root_path)
    anchor=float(root.GetAttribute("spring:fixedAnchorZ_m").Get())
    hanger=float(root.GetAttribute("spring:trayHangerHeight_m").Get())
    length=anchor-(float(tray_local_z)+hanger)
    if not .08<length<.30:raise ValueError("Physical spring length outside visual range")
    p=stage.GetPrimAtPath(root_path+"/Frame/SpringVisual")
    mesh=next(UsdGeom.Mesh(q) for q in Usd.PrimRange(p) if q.IsA(UsdGeom.Mesh))
    vertices,faces,normals=_geometry.helix_geometry(length)
    if len(mesh.GetPointsAttr().Get())!=len(vertices):raise ValueError("Stale spring mesh topology; reload final asset.usdc")
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v) for v in vertices]))
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v) for v in normals]))
    mesh.SetNormalsInterpolation("vertex")
    mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[min(v[i] for v in vertices) for i in range(3)]),Gf.Vec3f(*[max(v[i] for v in vertices) for i in range(3)])]))
    return length
