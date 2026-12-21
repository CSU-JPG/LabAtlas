"""KERN EHA500 display and readback only; measurement/tare process belongs to tasks."""
import math
from pxr import UsdGeom,Usd,Gf
SEGMENTS={0:'abcdef',1:'bc',2:'abdeg',3:'abcdg',4:'bcfg',5:'acdfg',6:'acdefg',7:'abc',8:'abcdefg',9:'abcdfg'}
TILT_RAD=math.atan(.14)
TARE_REST_M=(0,-.073-.027*math.cos(TILT_RAD)-.00035*math.sin(TILT_RAD),.040-.14*(.073-.015)+.00015-.027*math.sin(TILT_RAD)+.00035*math.cos(TILT_RAD))
TARE_OUTWARD_NORMAL=(0,-math.sin(TILT_RAD),math.cos(TILT_RAD))
def set_display_mass(stage,root,mass_g):
 if not math.isfinite(mass_g) or not -500<=mass_g<=500:raise ValueError('EHA500 display range is -500 to500g')
 digits=f'{mass_g:7.2f}'.replace('.','')
 for i,value in enumerate(digits):
  active='g' if value=='-' else '' if value==' ' else SEGMENTS[int(value)]
  for segment in 'abcdefg':
   prim=stage.GetPrimAtPath(f'{root}/Base/FrontPanel/Digit{i}_{segment}')
   if not prim:raise ValueError(f'Missing LCD segment {i}_{segment}')
   UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('inherited' if segment in active else 'invisible')
 stage.GetPrimAtPath(root).GetAttribute('lab:displayMassG').Set(float(mass_g))
def display_visible_segments(stage,root):
 return [''.join(segment for segment in 'abcdefg' if UsdGeom.Imageable(stage.GetPrimAtPath(f'{root}/Base/FrontPanel/Digit{i}_{segment}')).ComputeVisibility()!='invisible') for i in range(6)]
def button_displacement_m(stage,root):
 """Static/synchronized USD only. During physics use native-pose function below.
 XformCache does not synchronize physics/Fabric back to USD.
 """
 cache=UsdGeom.XformCache(Usd.TimeCode.Default());base=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+'/Base'))
 current=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root+'/TareButton')).ExtractTranslation();local=base.GetInverse().Transform(current)
 return float((Gf.Vec3d(*TARE_REST_M)-local)*Gf.Vec3d(*TARE_OUTWARD_NORMAL))

def button_displacement_from_physics_poses(base_position,base_quaternion_wxyz,tare_position):
 """Read native physics poses, e.g. each RigidPrim.get_world_poses()[0/1][0].
 No USD/Fabric synchronization is needed. Quaternion order is w,x,y,z.
 Positive displacement means inward along the panel normal, in metres.
 """
 b=tuple(float(v) for v in base_position);p=tuple(float(v) for v in tare_position)
 q=tuple(float(v) for v in base_quaternion_wxyz);length=math.sqrt(sum(v*v for v in q))
 if length==0:raise ValueError('Base quaternion must be nonzero')
 w,x,y,z=(v/length for v in q)
 def rotate(v):
  tx=2*(y*v[2]-z*v[1]);ty=2*(z*v[0]-x*v[2]);tz=2*(x*v[1]-y*v[0])
  return (v[0]+w*tx+y*tz-z*ty,v[1]+w*ty+z*tx-x*tz,v[2]+w*tz+x*ty-y*tx)
 local_rest=rotate(TARE_REST_M);normal=rotate(TARE_OUTWARD_NORMAL)
 return sum((b[i]+local_rest[i]-p[i])*normal[i] for i in range(3))
