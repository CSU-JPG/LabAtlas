"""Render-only flexible cord; dynamic bodies constrained by D6 radial distance limit.
Support can be a world-height callable or constant. It may represent separate
tray and balance-pan support surfaces. No body pose is edited by this module.
"""
import math,numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf,Vt
LENGTH=.25;RADIUS=.00025;N=129;SIDES=8

def length(p):return float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
def centerline(a,b,support=None):
 a,b=np.asarray(a,float),np.asarray(b,float);t=np.linspace(0,1,N);base=(1-t[:,None])*a+t[:,None]*b
 if np.linalg.norm(b-a)>=LENGTH-1e-6:return base
 d=b-a;side=np.cross([0,0,1],d);side=side/max(np.linalg.norm(side),1e-12) if np.linalg.norm(side)>1e-9 else np.array([0,1,0])
 def path(amp):
  p=base.copy();p[:,2]-=amp*np.sin(math.pi*t)
  if support is not None:
   p+=side[None,:]*(amp*.5*np.sin(4*math.pi*t))[:,None]
   for i in range(1,N-1):p[i,2]=max(p[i,2],(support(p[i,0],p[i,1]) if callable(support) else support)+RADIUS)
  return p
 lo,hi=0.,LENGTH
 for _ in range(36):
  mid=(lo+hi)/2
  if length(path(mid))<LENGTH:lo=mid
  else:hi=mid
 return path((lo+hi)/2)
def update(stage,root,body_matrix=None,ring_matrix=None,support=None):
 cache=UsdGeom.XformCache();bm=body_matrix if body_matrix is not None else cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+'/Body'));rm=ring_matrix if ring_matrix is not None else cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+'/Ring'));j=UsdPhysics.Joint(stage.GetPrimAtPath(root+'/CableLimit'));a=bm.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()));b=rm.Transform(Gf.Vec3d(j.GetLocalPos1Attr().Get()));ps=centerline(a,b,support);inv=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root)).GetInverse();verts=[]
 for i,p in enumerate(ps):
  t=ps[min(N-1,i+1)]-ps[max(0,i-1)];t/=max(np.linalg.norm(t),1e-12);n=np.cross(t,[0,0,1]);n=n/max(np.linalg.norm(n),1e-12) if np.linalg.norm(n)>1e-6 else np.array([1.,0,0]);bi=np.cross(t,n)
  for k in range(SIDES):verts.append(Gf.Vec3f(inv.Transform(Gf.Vec3d(*(p+RADIUS*(math.cos(k*2*math.pi/SIDES)*n+math.sin(k*2*math.pi/SIDES)*bi))))))
 path=root+'/CableVisual';m=UsdGeom.Mesh(stage.GetPrimAtPath(path))
 if not m:
  m=UsdGeom.Mesh.Define(stage,path);counts=[];indices=[]
  for i in range(N-1):
   for k in range(SIDES):counts.append(4);indices += [i*SIDES+k,i*SIDES+(k+1)%SIDES,(i+1)*SIDES+(k+1)%SIDES,(i+1)*SIDES+k]
  counts += [SIDES,SIDES];indices += list(reversed(range(SIDES)))+list(range((N-1)*SIDES,N*SIDES));m.CreateFaceVertexCountsAttr(counts);m.CreateFaceVertexIndicesAttr(indices);m.CreateSubdivisionSchemeAttr('none');m.CreateDisplayColorAttr([Gf.Vec3f(.18,.19,.20)])
  UsdGeom.Imageable(stage.GetPrimAtPath(root+'/SM_PHYWE_Gray_Flexible_Line')).MakeInvisible()
 m.GetPointsAttr().Set(Vt.Vec3fArray(verts));m.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(m.GetPointsAttr().Get()))
 return {'endpoint_distance_m':float(np.linalg.norm(np.asarray(a)-np.asarray(b))),'visual_length_m':length(ps),'free_length_m':LENGTH}
def rest_layout(origin=(0,0,0)):
 p=np.asarray(origin,float);return {'body_position_m':p.tolist(),'body_quaternion_wxyz':[1,0,0,0],'ring_position_m':(p+[.043,0,.0015875]).tolist(),'ring_quaternion_wxyz':[1,0,0,0]}
