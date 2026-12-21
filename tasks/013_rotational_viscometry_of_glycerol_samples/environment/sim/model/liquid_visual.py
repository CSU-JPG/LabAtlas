"""Closed optical liquid meshes and time-varying, smooth interface normals."""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from .dimensions import BEAKER_FLOOR, BEAKER_INNER_RADIUS
from .fluid import radii_at
from .surface import AREA

SIDES = 96
WALL_GAP = .00015
HEEL_Z = np.array([BEAKER_FLOOR+.00020, .0055, .007, .010])
FILLET_R = np.array([0., .00009, .00024, .00044, .00063])
FILLET_Z = np.array([-.00058, -.00029, -.00012, -.000025, 0.])


def solution_material(stage, path, ior, roughness, scattering_depth=0.):
    material = UsdShade.Material.Define(stage,path)
    shader = UsdShade.Shader.Define(stage,f"{path}/Optics")
    shader.SetSourceAsset(Sdf.AssetPath("OmniSurface/OmniSurfaceBase.mdl"),"mdl")
    shader.SetSourceAssetSubIdentifier("OmniSurfaceBase","mdl")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    values = (
        ("enable_specular_transmission", Sdf.ValueTypeNames.Bool, True),
        ("specular_transmission_weight", Sdf.ValueTypeNames.Float, 1.),
        ("specular_transmission_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.)),
        ("specular_reflection_ior", Sdf.ValueTypeNames.Float, ior),
        ("specular_reflection_roughness", Sdf.ValueTypeNames.Float, roughness),
        ("specular_transmission_scattering_depth", Sdf.ValueTypeNames.Float, scattering_depth),
        ("diffuse_reflection_weight", Sdf.ValueTypeNames.Float, 0.),
        ("emission_weight", Sdf.ValueTypeNames.Float, 0.),
        ("thin_walled", Sdf.ValueTypeNames.Bool, False),
    )
    for name,dtype,value in values:
        shader.CreateInput(name,dtype).Set(value)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(),"out")
    preview = UsdShade.Shader.Define(stage,f"{path}/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    for name,value in (("roughness",roughness),("ior",ior),("opacity",.07)):
        preview.CreateInput(name,Sdf.ValueTypeNames.Float).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),"surface")
    return material


def set_shadow_refraction(prim, enabled):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "enableFastRefractionShadow",Sdf.ValueTypeNames.Bool,UsdGeom.Tokens.constant).Set(enabled)


def volume_vertices(fill):
    outer = BEAKER_INNER_RADIUS-WALL_GAP
    azimuth = np.linspace(0.,math.tau,SIDES,endpoint=False)
    heel = radii_at(HEEL_Z)-WALL_GAP
    rings = np.r_[heel,outer-FILLET_R,np.linspace(outer-.0014,.0015,24)]
    heights = np.r_[HEEL_Z,fill+FILLET_Z,np.full(24,fill)]
    xyz = np.stack((rings[:,None]*np.cos(azimuth),rings[:,None]*np.sin(azimuth),
                    np.broadcast_to(heights[:,None],(len(rings),SIDES))),axis=-1)
    return np.vstack(((0.,0.,HEEL_Z[0]),xyz.reshape(-1,3),(0.,0.,fill)))


def faces_for(points):
    rings=(len(points)-2)//SIDES
    faces=[]
    for k in range(rings-1):
        for i in range(SIDES):
            a=1+k*SIDES+i
            b=1+k*SIDES+(i+1)%SIDES
            faces.append((a,b,b+SIDES,a+SIDES))
    for i in range(SIDES):
        faces.append((0,1+(i+1)%SIDES,1+i))
    last=1+(rings-1)*SIDES
    for i in range(SIDES):
        faces.append((last+i,last+(i+1)%SIDES,len(points)-1))
    return faces


def normalise(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)


def vertex_normals(points):
    rings=points[1:-1].reshape(-1,SIDES,3)
    before=np.concatenate((np.broadcast_to(points[0],(1,SIDES,3)),rings[:-1]))
    after=np.concatenate((rings[1:],np.broadcast_to(points[-1],(1,SIDES,3))))
    radial=normalise(rings-before)+normalise(after-rings)
    circular=np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1)
    field=normalise(np.cross(circular,radial))
    last=rings[-1]
    slope_x=(last[0,2]-last[SIDES//2,2])/(last[0,0]-last[SIDES//2,0])
    slope_y=(last[SIDES//4,2]-last[3*SIDES//4,2])/(last[SIDES//4,1]-last[3*SIDES//4,1])
    return np.vstack(((0.,0.,-1.),field.reshape(-1,3),normalise(np.array([-slope_x,-slope_y,1.]))))


class OpticalSurface:
    def __init__(self, mesh, surface, meniscus_height):
        self.mesh=mesh
        self.surface=surface
        self.base=volume_vertices(surface.nominal_level)
        self.start=mesh.GetPrim().GetAttribute("liquid:surfaceStartIndex").Get()
        self.corners=np.array(mesh.GetFaceVertexIndicesAttr().Get())
        self.bottom_slice=slice(len(self.corners)-6*SIDES,len(self.corners)-3*SIDES)
        quads=self.corners[:-6*SIDES].reshape(-1,4)
        triangles=np.concatenate((quads[:,[0,1,2]],quads[:,[0,2,3]],
                                  self.corners[-6*SIDES:].reshape(-1,3)))
        all_triangles=self.base[triangles]
        volume=np.einsum('ij,ij->',all_triangles[:,0],np.cross(all_triangles[:,1],all_triangles[:,2]))/6.
        top=triangles[np.all(triangles>=self.start,axis=1)]-self.start
        xy=self.base[self.start:,:2]
        faces=xy[top]
        v=faces[:,1]-faces[:,0]
        w=faces[:,2]-faces[:,0]
        areas=.5*(v[:,0]*w[:,1]-v[:,1]*w[:,0])
        self.cap_area=float(areas.sum())
        weights=np.bincount(top.ravel(),weights=np.repeat(areas/3.,3),minlength=len(xy))/self.cap_area
        self.basis=surface.modes(xy)
        self.basis-=weights@self.basis
        rim=surface.meniscus(xy,meniscus_height)
        self.offset=self.base[self.start:,2]-surface.nominal_level+rim-weights@rim
        self.offset+=(surface.volume_m3-volume)/self.cap_area
        self.previous=None

    def update(self):
        signature=np.r_[self.surface.level,self.surface.heights]
        if self.previous is not None and np.max(np.abs(signature-self.previous))<2.e-7:
            return
        points=self.base.copy()
        level=self.surface.nominal_level+AREA/self.cap_area*(signature[0]-self.surface.nominal_level)
        points[self.start:,2]=level+self.offset+np.einsum('ij,j->i',self.basis,signature[1:])
        normals=vertex_normals(points)[self.corners]
        normals[self.bottom_slice]=(0.,0.,-1.)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        self.previous=signature


def closed_liquid(stage,path,surface,meniscus_height,material):
    mesh=UsdGeom.Mesh.Define(stage,path)
    points=volume_vertices(surface.nominal_level)
    faces=faces_for(points)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr()
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.GetPrim().CreateAttribute("liquid:surfaceStartIndex",Sdf.ValueTypeNames.Int).Set(1+len(HEEL_Z)*SIDES)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    set_shadow_refraction(mesh.GetPrim(),False)
    initial=OpticalSurface(mesh,surface,meniscus_height)
    initial.update()
    return mesh
