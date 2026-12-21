"""Task-local AV-6 power adapter, seated connectors and routed leads."""
from __future__ import annotations

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

POWER = "/World/DVEPower"
CARRIAGE = "/World/Viscometer/Model/Carriage"
PLUG = CARRIAGE + "/PowerPlug"
SOCKET = CARRIAGE + "/Rear_DC_Socket"
DEFAULT_BRICK = (-.265, 1.195, .9158)


def box(stage, path, p, size, mat, angle=0.):
    cube=UsdGeom.Cube.Define(stage,path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*p))
    if angle:
        cube.AddRotateYOp().Set(angle)
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    return cube


def cylinder(stage,path,p,r,h,mat):
    part=UsdGeom.Cylinder.Define(stage,path)
    part.CreateAxisAttr("Y")
    part.CreateRadiusAttr(r)
    part.CreateHeightAttr(h)
    part.AddTranslateOp().Set(Gf.Vec3d(*p))
    UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
    return part


def sample_spline(anchors,count):
    points=np.asarray(anchors,dtype=float)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    t=np.linspace(0.,s[-1],count)
    xy=CubicSpline(s,points[:,:2],axis=0,bc_type="natural")(t)
    z=PchipInterpolator(s,points[:,2])(t)
    return np.column_stack((xy,z))


def dc_anchors(start, slack, brick=DEFAULT_BRICK):
    x,y,z=start
    bx,by,bz=brick
    dc_out=(bx,by-.052,bz+.002)
    return [start,
            (x-.015,y+.018,z-.008),
            (x-.055,y+.056,z-.042),
            (-.190,1.032,.995),
            (-.225,1.038,.924),
            (-.258,1.048-slack*.15,.9035),
            (-.302-slack*.05,1.076-slack*.10,.9035),
            (-.304-slack*.04,1.118+slack*.04,.9045),
            (bx-.010,by-.072,.913),
            dc_out]


def cable_points(anchors,radius,count=108,sides=10,min_z=.900):
    line=sample_spline(anchors,count)
    if min_z is not None:
        line[:,2]=np.maximum(line[:,2],min_z+radius+.0006)
    tangent=np.gradient(line,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    # Parallel-transport (Bishop) frame eliminates twist kinks on steep segments.
    a=np.zeros_like(tangent)
    b=np.zeros_like(tangent)
    h=np.array([0.,0.,1.]) if abs(tangent[0,2])<.9 else np.array([1.,0.,0.])
    v=np.cross(tangent[0],h)
    a[0]=v/np.linalg.norm(v)
    b[0]=np.cross(tangent[0],a[0])
    for i in range(1,count):
        t0,t1=tangent[i-1],tangent[i]
        axis=np.cross(t0,t1)
        sin_ang=np.linalg.norm(axis)
        if sin_ang>1e-7:
            axis/=sin_ang
            cos_ang=float(np.clip(np.dot(t0,t1),-1.,1.))
            ang=math.atan2(sin_ang,cos_ang)
            v=a[i-1]
            # Rodrigues rotation of previous normal onto the new normal plane.
            v=v*math.cos(ang)+np.cross(axis,v)*math.sin(ang)+axis*np.dot(axis,v)*(1.-math.cos(ang))
        else:
            v=a[i-1]
        v=v-np.dot(v,t1)*t1
        a[i]=v/np.linalg.norm(v)
        b[i]=np.cross(t1,a[i])
    theta=np.linspace(0,math.tau,sides,endpoint=False)
    rings=line[:,None,:]+radius*(a[:,None,:]*np.cos(theta)[None,:,None]+
                                  b[:,None,:]*np.sin(theta)[None,:,None])
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(rings.reshape(-1,3),dtype=np.float32))


def cable(stage,path,anchors,radius,mat,count=108,sides=10,min_z=.900):
    m=UsdGeom.Mesh.Define(stage,path)
    m.CreateSubdivisionSchemeAttr("none")
    faces=[]
    for i in range(count-1):
        for j in range(sides):
            k=(j+1)%sides
            faces.append((i*sides+j,i*sides+k,(i+1)*sides+k,(i+1)*sides+j))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4]*len(faces)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([v for f in faces for v in f]))
    m.CreatePointsAttr(cable_points(anchors,radius,count,sides,min_z=min_z))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def design_path(start,length,brick=DEFAULT_BRICK):
    def excess(sag):
        xyz=sample_spline(dc_anchors(start,sag,brick),108)
        xyz[:,2]=np.maximum(xyz[:,2],.90285)
        return np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()-length
    if excess(0.) >= 0.:
        raise RuntimeError("DC lead has insufficient service slack at the loaded height.")
    return dc_anchors(start,brentq(excess,0.,.65),brick)


def translation(stage,path):
    xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
    return np.asarray(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(),dtype=float)


def build_power(stage,cfg,make_material):
    spec=cfg["power"]
    outlet=stage.GetPrimAtPath(spec["outlet_prim"])
    if not outlet:
        raise RuntimeError("The selected lab outlet is missing.")
    root=UsdGeom.Xform.Define(stage,POWER).GetPrim()
    root.CreateRelationship("power:sourceOutlet").SetTargets([outlet.GetPath()])
    for name,value in (("supplyAC",spec["mains_voltage_v"]),("ratedOutputDC",spec["output_voltage_v"])):
        root.CreateAttribute("power:"+name,Sdf.ValueTypeNames.Float).Set(value)
    jacket=make_material(stage,POWER+"/Jacket",(.021,.023,.026),.55)
    abs_shell=make_material(stage,POWER+"/PC_ABS",(.037,.039,.042),.43)
    steel=make_material(stage,POWER+"/Nickel",(.47,.49,.53),.29,.9)
    pin_mat=make_material(stage,POWER+"/Pins",(.51,.40,.23),.27,.78)
    label=make_material(stage,POWER+"/NamePlate",(.28,.29,.30),.67)
    x,y,z=spec["outlet_seat_world_m"]
    seat=UsdGeom.Xform.Define(stage,POWER+"/MainsSeat")
    seat.AddTranslateOp().Set(Gf.Vec3d(x,y,z))
    box(stage,POWER+"/MainsPlug/Housing",(x,y-.015,z),(.040,.030,.034),abs_shell)
    box(stage,POWER+"/MainsPlug/Face",(x,y-.0011,z),(.038,.0022,.032),jacket)
    for idx,(xx,zz,theta) in enumerate(((-.015,0.,0.),(.015,0.,0.),(0.,-.009,0.))):
        box(stage,POWER+f"/MainsPlug/Blade_{idx}",(x+xx,y+.0055,z+zz),(.0022,.012,.0095 if idx<2 else .0045),pin_mat,theta)
    cylinder(stage,POWER+"/MainsPlug/BendRelief",(x,y-.034,z),.0058,.016,abs_shell)
    brick=tuple(spec.get("brick_world_m",DEFAULT_BRICK))
    bx,by,bz=brick
    box(stage,POWER+"/AV6/Body",(bx,by,bz),(.052,.100,.031),abs_shell)
    box(stage,POWER+"/AV6/CaseSeam",(bx,by,bz-.001),(.0526,.1005,.0012),jacket)
    box(stage,POWER+"/AV6/RatingPlate",(bx,by,bz+.0157),(.033,.062,.0004),label)
    box(stage,POWER+"/AV6/MainsConnector",(bx,by+.060,bz),(.028,.024,.020),jacket)
    cylinder(stage,POWER+"/AV6/DCRelief",(bx,by-.052,bz+.002),.004,.012,jacket)
    mains_anchors=[tuple(pt) for pt in spec["mains_cord_anchors"]] if "mains_cord_anchors" in spec else [
        (x,y-.040,z),(x+.005,y-.066,z-.017),(x+.050,y-.037,z-.142),
        (x+.120,y+.013,z-.332),(-.490,1.225,.9040),(-.390,1.285,.9040),
        (bx-.030,by+.117,.9055),(bx,by+.103,.9125),(bx,by+.080,bz),(bx,by+.065,bz),
    ]
    cable(stage,POWER+"/MainsCord",mains_anchors,.0030,jacket,count=108,sides=12)
    plug=UsdGeom.Xform.Define(stage,PLUG)
    plug.AddTranslateOp().Set(Gf.Vec3d(.012,.100,.063))
    cylinder(stage,PLUG+"/ThreadedCollar",(0.,.0045,0.),.0063,.0090,steel)
    cylinder(stage,PLUG+"/MouldedBody",(0.,.014,0.),.0055,.015,jacket)
    for i in range(4):
        cylinder(stage,PLUG+f"/StrainRelief_{i}",(0.,.022+i*.0021,0.),.0047-i*.00045,.0015,jacket)
    tail=UsdGeom.Xform.Define(stage,PLUG+"/LeadEnd")
    tail.AddTranslateOp().Set(Gf.Vec3d(0.,.029,0.))
    start=translation(stage,PLUG+"/LeadEnd")
    cable(stage,POWER+"/DCCord",design_path(start,spec["dc_length_m"],brick),.00225,jacket,count=108,sides=12)
    return connected(stage,spec)


def connected(stage,spec):
    outlet=stage.GetPrimAtPath(spec["outlet_prim"])
    if not outlet or not stage.GetPrimAtPath(PLUG):
        return False
    seat=translation(stage,POWER+"/MainsSeat")
    dc=translation(stage,PLUG)
    socket=translation(stage,SOCKET)
    b=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"]).ComputeWorldBound(outlet).ComputeAlignedRange()
    low,high=np.array(b.GetMin()),np.array(b.GetMax())
    in_receptacle=np.all(seat>=low-.004) and np.all(seat<=high+.004)
    return bool(in_receptacle and np.linalg.norm(dc-socket)<.006 and
                100<=spec["mains_voltage_v"]<=240 and spec["output_voltage_v"]==12)


def update_power_visual(stage,spec,previous):
    start=translation(stage,PLUG+"/LeadEnd")
    if previous is not None and np.linalg.norm(start-previous)<.00015:
        return previous
    brick=tuple(spec.get("brick_world_m",DEFAULT_BRICK))
    m=UsdGeom.Mesh(stage.GetPrimAtPath(POWER+"/DCCord"))
    m.GetPointsAttr().Set(cable_points(design_path(start,spec["dc_length_m"],brick),.00225,count=108,sides=12))
    return start
