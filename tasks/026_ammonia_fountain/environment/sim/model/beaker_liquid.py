"""Gravity-aligned beaker water and conservative visual spill parcels."""

import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

RADIUS = .03455
BOTTOM = .0042
RIM = .088
AREA = math.pi * RADIUS**2


def _disk_integral(x):
    """Integral of the area of a unit disk left of x, starting at -1."""
    if x <= -1.:
        return 0.
    if x >= 1.:
        return math.pi * x
    s = math.sqrt(1. - x*x)
    return x * (math.asin(x) + math.pi/2) + s - s**3/3


def volume_below(up, height):
    """Millilitres of the calibrated cylindrical interior below a plane."""
    axial = float(up[2])
    side = math.hypot(*up[:2])
    if side < 1e-7:
        depth = height - BOTTOM if axial > 0. else RIM + height
        return 1e6 * AREA * min(RIM - BOTTOM, max(0., depth))
    width = RADIUS * side
    a, b = (height - axial*BOTTOM)/width, (height - axial*RIM)/width
    if abs(axial) < 1e-6:
        x = min(1., max(-1., (a+b)/2))
        return 1e6 * (RIM-BOTTOM) * RADIUS**2 * (
            math.asin(x) + math.pi/2 + x*math.sqrt(1.-x*x))
    return 1e6 * RADIUS**2 * (RIM-BOTTOM) * max(
        0., (_disk_integral(a)-_disk_integral(b))/(a-b))


def surface_height(up, volume):
    side = math.hypot(*up[:2]) * RADIUS
    low = min(up[2]*BOTTOM, up[2]*RIM) - side
    high = max(up[2]*BOTTOM, up[2]*RIM) + side
    if up[2] >= .9999999:
        return min(high, BOTTOM + max(0., volume)*1e-6/AREA)
    for _ in range(19):
        mid = (low + high)/2
        if volume_below(up, mid) < volume:
            low = mid
        else:
            high = mid
    return (low + high)/2


def tilted_surface(up, height):
    """Closed water mesh clipped by a plane perpendicular to gravity."""
    phi = np.arange(56)*math.tau/56
    rim_xy = np.column_stack((np.cos(phi), np.sin(phi))) * RADIUS
    vertices = np.vstack([np.column_stack((rim_xy, np.full(56, z))) for z in (BOTTOM,RIM)])
    d = vertices @ up - height
    i = np.arange(56)
    edges = np.column_stack((np.r_[i,i+56,i], np.r_[np.roll(i,-1),np.roll(i,-1)+56,i+56]))
    a,b = edges[d[edges[:,0]] * d[edges[:,1]] < 0.].T
    f = d[a]/(d[a]-d[b])
    points = np.vstack((vertices[d<=0.], vertices[a]+f[:,None]*(vertices[b]-vertices[a])))
    if len(points) < 4 or np.linalg.matrix_rank(points-points[0], tol=1e-10) < 3:
        return None
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    normals = hull.equations[:,:3]
    p,q,r = points[faces].transpose(1,0,2)
    flip = np.einsum("ij,ij->i",np.cross(q-p,r-p),normals) < 0
    faces[flip] = faces[flip, ::-1]
    return points,faces.tolist(),np.repeat(normals,3,axis=0)


class Spill:
    """Track overflowing water until it hits the measured tabletop or goes off the bench."""

    def __init__(self, stage, position, material):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default","render","proxy","guide"], False, True)
        root = stage.GetPrimAtPath("/World/Laboratory/StaticCollisionProxies")
        support = []
        for prim in root.GetChildren():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
            if abs(hi[2]-position[2]) < .004 and np.all(lo[:2]<position[:2]) and np.all(hi[:2]>position[:2]):
                support.append((np.prod(hi[:2]-lo[:2]), lo, hi, str(prim.GetPath())))
        if not support:
            raise ValueError("The water beaker has no measured tabletop support")
        _, self.lo, self.hi, self.table_path = max(support, key=lambda item: item[0])
        self.air = []
        self.puddles = {}
        self.off_table_ml = 0.
        self.dirty = False
        self.drops = self._instancer(stage, "/World/Experiment/BeakerSpillDrops", material)
        self.pool = self._instancer(stage, "/World/Experiment/BeakerSpillPools", material, film=True)

    @staticmethod
    def _instancer(stage, path, material, *, film=False):
        inst = UsdGeom.PointInstancer.Define(stage, path)
        if film:
            # A thin surface leaves the table visible under the water.
            prototype = UsdGeom.Mesh.Define(stage, path+"/Water")
            phi = np.arange(72)*math.tau/72
            radius = 1. + .035*np.sin(5*phi+.8) + .025*np.cos(9*phi)
            rim = [Gf.Vec3f(r*math.cos(a),r*math.sin(a),0.) for r,a in zip(radius,phi)]
            prototype.CreatePointsAttr([Gf.Vec3f(0.,0.,.12),*rim])
            prototype.CreateFaceVertexCountsAttr([3]*len(rim))
            prototype.CreateFaceVertexIndicesAttr([i for j in range(len(rim))
                                                   for i in (0,j+1,(j+1)%len(rim)+1)])
            prototype.CreateSubdivisionSchemeAttr("none")
            material = UsdShade.Material.Define(stage,"/World/Experiment/Materials/TableWaterFilm")
            shader = UsdShade.Shader.Define(stage,str(material.GetPath())+"/Surface")
            types = Sdf.ValueTypeNames
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor",types.Color3f).Set(Gf.Vec3f(.77,.79,.8))
            shader.CreateInput("roughness",types.Float).Set(.12)
            shader.CreateInput("ior",types.Float).Set(1.333)
            shader.CreateInput("opacity",types.Float).Set(.20)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
        else:
            prototype = UsdGeom.Sphere.Define(stage,path+"/Water")
            prototype.CreateRadiusAttr(1.)
        UsdGeom.PrimvarsAPI(prototype.GetPrim()).CreatePrimvar(
            "enableFastRefractionShadow",Sdf.ValueTypeNames.Bool).Set(False)
        UsdShade.MaterialBindingAPI.Apply(prototype.GetPrim()).Bind(material)
        inst.CreatePrototypesRel().SetTargets([prototype.GetPath()])
        Spill._write(inst,[],[])
        return inst

    def advance(self, dt, position, rotation, linear, angular, volume):
        up = rotation.inv().apply([0.,0.,1.])
        slope = math.hypot(*up[:2])
        lip = np.array([0.,0.,RIM])
        if slope > 1e-7:
            lip[:2] = -up[:2]*(RADIUS/slope)
        rim_height = float(lip @ up)
        capacity = volume_below(up, rim_height)
        excess = max(0., volume-capacity)
        out = 0.
        head = surface_height(up, volume) - rim_height if excess > 1e-5 else 0.
        if head > 0.:
            width = min(2*RADIUS, 2*math.sqrt(2*RADIUS*head))
            speed = math.sqrt(2*9.81*head)
            out = min(excess, .41*width*speed*head*1e6*dt)
            offset = rotation.apply(lip)
            direction = rotation.apply([*lip[:2],0.])
            direction[2] = 0.
            direction /= max(1e-8, np.linalg.norm(direction))
            self.air.append((position+offset, linear+np.cross(angular,offset)+direction*speed,out))
            self.dirty = True
        active = []
        for p,v,ml in self.air:
            new_v = v + [0.,0.,-9.81*dt]
            q = p + (v+new_v)*(dt/2)
            if q[2] <= self.hi[2] and new_v[2] < 0.:
                frac = np.clip((p[2]-self.hi[2])/max(1e-9,p[2]-q[2]),0.,1.)
                xy = (p + frac*(q-p))[:2]
                if np.all(self.lo[:2]<xy) and np.all(xy<self.hi[:2]):
                    key = tuple(np.floor(xy/.04).astype(int))
                    sum_xy,total = self.puddles.get(key, (np.zeros(2),0.))
                    self.puddles[key] = (sum_xy+ml*xy,total+ml)
                else:
                    self.off_table_ml += ml
            else:
                active.append((q,new_v,ml))
        self.dirty |= bool(self.air)
        self.air = active
        return out

    @staticmethod
    def _write(inst, positions, scales):
        with Sdf.ChangeBlock():
            inst.CreateProtoIndicesAttr(Vt.IntArray(len(positions),0))
            inst.CreatePositionsAttr(Vt.Vec3fArray(positions))
            inst.CreateScalesAttr(Vt.Vec3fArray(scales))

    def sync(self):
        if not self.dirty:
            return
        self.dirty = False
        positions, scales = [], []
        for p,v,ml in self.air:
            radius = (ml*1e-6*3/(4*math.pi))**(1/3)
            positions.append(Gf.Vec3f(*p))
            scales.append(Gf.Vec3f(radius, radius, radius*(1+min(2.,np.linalg.norm(v)))))
        self._write(self.drops,positions,scales)
        positions, scales = [], []
        for sum_xy, ml in self.puddles.values():
            xy = sum_xy/ml
            radius = math.sqrt(ml*1e-6/(math.pi*.001))
            room = np.minimum(xy-self.lo[:2],self.hi[:2]-xy)/1.06
            rx,ry = np.minimum(radius,room)
            height = .0006
            positions.append(Gf.Vec3f(*xy,self.hi[2]+height+.00015))
            scales.append(Gf.Vec3f(rx,ry,height))
        self._write(self.pool,positions,scales)
