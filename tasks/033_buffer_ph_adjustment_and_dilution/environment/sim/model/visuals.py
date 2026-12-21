from pathlib import Path
"""Gravity-aligned water surfaces and conservative transfer streams; no scene teleportation."""
import math,json
import numpy as np
from pxr import UsdGeom,UsdShade,Gf,Sdf
from .liquid_surface import CavityProfile,inset_render_points
from .liquid_material import create
from .display import BASE, material
from scipy.spatial.transform import Rotation
from simbench.workcell.native_session import DT

def rot(q):
 return Rotation.from_quat(q, scalar_first=True)

class Visuals:
 def __init__(self,runtime):
  self.r=runtime;self.stage=runtime.stage;self.mat=create(self.stage,BASE+'/Flows/Water');self.cavities={};self.meshes={};self.cache={};self.drop=None
  beaker=runtime.stage.GetPrimAtPath(runtime.meta['objects']['Beaker']['body']);table=np.asarray(beaker.GetAttribute('beaker:levelVolume').Get(),float)
  info=json.loads(Path(__file__).with_name('flask_geometry.json').read_text());profile=np.asarray(info['inner_profile'][1:],float)
  dv=np.pi*np.diff(profile[:,0])*(profile[:-1,1]**2+profile[:-1,1]*profile[1:,1]+profile[1:,1]**2)/3*1e6
  flask=np.column_stack([profile[:,0],np.r_[0.,np.cumsum(dv)],profile[:,1]])
  # 250 mL flexible wash-bottle inner inventory remains visible through translucent LDPE.
  bottle=runtime.stage.GetPrimAtPath(runtime.meta['objects']['WashBottle']['body']);wa=bottle.GetAttribute('washbottle:levelVolume');wash=np.asarray(wa.Get(),float)
  reservoir=np.array([[.048,0.,.00675],[.061,math.pi*.00675**2*.013*1e6,.00675]])
  for name,tab in [('Beaker',table),('Flask',flask),('WashBottle',wash),('Dispenser',reservoir)]:
   cavity=CavityProfile(tab);self.cavities[name]=cavity;p=cavity.visual_profile(1.);n=32
   faces=[]
   for k in range(len(p)-1):
    for j in range(n):faces.append([k*n+j,k*n+(j+1)%n,(k+1)*n+(j+1)%n,(k+1)*n+j])
   faces+=[list(range(n-1,-1,-1)),list(range((len(p)-1)*n,len(p)*n))]
   path=runtime.meta['objects'][name]['body']+'/BufferLiquid';mesh=UsdGeom.Mesh.Define(self.stage,path);mesh.CreateSubdivisionSchemeAttr('none');self.bind(mesh);self.meshes[name]=(mesh,p,faces)
  self.streams={}
  for name in ['pour','water','flask_spill']:
   mesh=UsdGeom.Mesh.Define(self.stage,BASE+'/Flows/'+name);mesh.CreateSubdivisionSchemeAttr('none');self.bind(mesh);self.streams[name]=mesh
  self.drop_geom=UsdGeom.Sphere.Define(self.stage,BASE+'/Flows/Dose');self.drop_geom.CreateRadiusAttr((3*self.r.parameters['dose_ml']*1e-6/(4*math.pi))**(1/3));self.bind(self.drop_geom);self.drop_op=self.drop_geom.AddTranslateOp();self.drop_geom.CreateVisibilityAttr('invisible')
  self.last_doses=0;self.active_until={};self.last_stirring=None;self.off_led=material(self.stage,BASE+'/Flows/OffLED',(.015,.025,.016),roughness=.45);self.update()
 def bind(self,geom):
  UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(self.mat);geom.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow',Sdf.ValueTypeNames.Bool).Set(False)
 def clip(self,points,faces,n,h):
  polygons=[];crossings=[]
  for face in faces:
   points_in=[points[i] for i in face];out=[]
   for a,b in zip(points_in,points_in[1:]+points_in[:1]):
    da=float(a@n-h);db=float(b@n-h)
    if da<=1e-10:out.append(a)
    if (da<0)!=(db<0):p=a+(b-a)*da/(da-db);out.append(p);crossings.append(p)
   if len(out)>=3:polygons.append(out)
  if len(crossings)>=3:
   arr=np.unique(np.round(np.asarray(crossings),9),axis=0);center=arr.mean(axis=0);axis=np.array([1.,0,0]) if abs(n[0])<.9 else np.array([0.,1,0]);u=np.cross(axis,n);u/=np.linalg.norm(u);v=np.cross(n,u);angles=np.arctan2((arr-center)@v,(arr-center)@u);polygons.append(list(arr[np.argsort(angles)]))
  return polygons
 def water_mesh(self,name,volume):
  mesh,profile,faces=self.meshes[name];mesh.CreateVisibilityAttr('inherited' if volume>1e-6 else 'invisible')
  if volume<=1e-6:return
  p,q=self.r.body_pose(name)
  normal=rot(q).inv().apply([0,0,1]);signature=np.r_[volume,normal]
  if name in self.cache and np.allclose(signature,self.cache[name],atol=1e-6):return
  self.cache[name]=signature;cavity=self.cavities[name];height=cavity.surface_height(min(volume,cavity.capacity_ml),normal);points,_=inset_render_points(profile,normal,height)
  polygons=self.clip(points,faces,normal,height);vertices=[];counts=[];indices=[]
  for poly in polygons:off=len(vertices);vertices.extend(poly);counts.append(len(poly));indices.extend(range(off,len(vertices)))
  mesh.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in vertices]);mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices)
 def jet(self,name,a,b,rate,visible,direction=None,initial_radius=None):
  mesh=self.streams[name];mesh.CreateVisibilityAttr('inherited' if visible else 'invisible')
  if not visible:return
  direction=np.array([0,0,-1.]) if direction is None else np.asarray(direction,float);direction/=np.linalg.norm(direction)
  initial_speed=rate*1e-6/(math.pi*initial_radius**2) if initial_radius is not None else .35;velocity=direction*initial_speed
  flight=(velocity[2]+math.sqrt(velocity[2]**2+2*9.81*max(0.,a[2]-b[2])))/9.81
  pts=[];n=20;rings=9
  for u in np.linspace(0,1,rings):
   t=flight*u;p=a+velocity*t+[0,0,-.5*9.81*t*t];tangent=velocity+[0,0,-9.81*t];speed=np.linalg.norm(tangent);tangent/=speed;radius=math.sqrt(rate*1e-6/(math.pi*speed))
   across=np.cross(tangent,[1.,0,0]);across/=np.linalg.norm(across);other=np.cross(tangent,across)
   for j in range(n):
    point=p+radius*(across*math.cos(2*math.pi*j/n)+other*math.sin(2*math.pi*j/n));pts.append(Gf.Vec3f(*map(float,point)))
  faces=[]
  for k in range(rings-1):
   for j in range(n):a0=k*n+j;b0=k*n+(j+1)%n;faces.append([a0,a0+n,b0+n,b0])
  faces+=[list(range(n)),list(range(rings*n-1,(rings-1)*n-1,-1))]
  mesh.CreatePointsAttr(pts);mesh.CreateFaceVertexCountsAttr([len(f) for f in faces]);mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
 def update(self):
  r=self.r;p=r.process;t=r.time
  if self.last_stirring!=p.stirring:
   if not p.stirring:
    for prim in UsdGeom.Xform(self.stage.GetPrimAtPath(BASE+'/Stirrer')).GetPrim().GetChildren():
     if prim.GetName().startswith('SM_StatusLED'):UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.off_led,bindingStrength='strongerThanDescendants')
   self.last_stirring=p.stirring
  for name,volume in [('Beaker',p.beaker_ml),('Flask',p.flask_ml),('WashBottle',p.water_ml),('Dispenser',p.reagent_ml)]:self.water_mesh(name,volume)
  if p.doses!=self.last_doses:self.drop=(t,r.point('Dispenser',[0,0,0]));self.last_doses=p.doses
  self.drop_geom.CreateVisibilityAttr('invisible')
  if self.drop:
   age=t-self.drop[0];at=self.drop[1]+[0,0,-.5*9.81*age*age];floor=r.body_pose('Beaker')[0][2]+self.cavities['Beaker'].upright_level(p.beaker_ml)[0]
   if at[2]>floor:self.drop_geom.CreateVisibilityAttr('inherited');self.drop_op.Set(Gf.Vec3d(*map(float,at)))
   else:self.drop=None
  funnel=r.point('Funnel',[0,0,.09564]);lip=r.point('Beaker',[-.0309,0,.0708]);washprim=r.stage.GetPrimAtPath(r.meta['objects']['WashBottle']['body']);nozzle=np.asarray(washprim.GetAttribute('washbottle:nozzleLocal').Get(),float);wtip=r.point('WashBottle',nozzle)
  self.jet('pour',lip,np.array([lip[0],lip[1],funnel[2]]),self.r.parameters['pour_rate_ml_s'],'pour' in p.last_flows)
  direction=rot(r.body_pose('WashBottle')[1]).apply(np.asarray(washprim.GetAttribute('washbottle:nozzleDirectionLocal').Get(),float));radius=float(washprim.GetAttribute('washbottle:nozzleInnerRadiusM').Get())
  water_visible='water' in p.last_flows or 'water_spill' in p.last_flows;end_z=funnel[2] if 'water' in p.last_flows else r.origin[2]+.001
  self.jet('water',wtip,np.array([wtip[0],wtip[1],end_z]),self.r.parameters['wash_rate_ml_s'],water_visible,direction,radius)
  spill = p.last_flows.get('flask_spill', 0.)
  if spill > 0.:
   normal = rot(r.body_pose('Flask')[1]).inv().apply([0, 0, 1])
   lip = r.point('Flask', self.cavities['Flask'].lowest_open_rim(normal))
   stop_z = min(lip[2] - .001, r.origin[2] + .001)
   self.jet('flask_spill',lip,np.array([lip[0],lip[1],stop_z]),spill/DT,True)
  else:
   self.streams['flask_spill'].CreateVisibilityAttr('invisible')
