"""Measured-spoon sweeping of a conserved dry NaCl inventory.

This is a bulk granular process approximation, not a DEM solver. No command sets
the spoon dose: native vessel poses sweep its measured open cavity through the
source bed; the scale remains the dosing instrument.
"""
from pathlib import Path
import json, math
import numpy as np

SCENE=Path(__file__).resolve().parents[1]/"scene"
UP=np.array([0.,0.,1.])

class SaltStock:
    def __init__(self,cfg,hz):
        self.dt=1/hz
        self.bulk=float(cfg.get("salt_bulk_density_g_ml",1.2))
        self.initial_g=float(cfg.get("salt_stock_initial_g",400.))
        self.repose=math.radians(float(cfg.get("salt_angle_of_repose_deg",33.)))
        self.profile=json.loads((SCENE/"salt_bottle_profile.json").read_text())
        self.z=np.asarray(self.profile["z_m"])
        self.radius=np.asarray(self.profile["radius_m"])
        self.floor=float(self.z[0]);self.mouth=float(self.z[-1])
        self.previous=None
        self.events=[]
        self.picked_up_g=0.
        self.last_state={}
        self._bed_cache=None
        self._measure_spoon()

    def _measure_spoon(self):
        from pxr import Usd,UsdGeom
        from scipy.interpolate import LinearNDInterpolator
        path=SCENE/"spoon_geometry.usdc"
        stage=Usd.Stage.Open(str(path))
        prim=next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "/Visuals/" in str(p.GetPath()))
        mesh=UsdGeom.Mesh(prim)
        vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        counts=list(mesh.GetFaceVertexCountsAttr().Get())
        indices=list(mesh.GetFaceVertexIndicesAttr().Get())
        triangles=[];offset=0
        for count in counts:
            face=indices[offset:offset+count];offset+=count
            triangles.extend((face[0],face[i],face[i+1]) for i in range(1,count-1))
        faces=np.asarray(triangles,dtype=int)
        tri=vertices[faces]
        area=.5*np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]
        self.rim_z=float(vertices[vertices[:,0]<=-.05,2].max())
        mask=(area>1.e-13)&(tri[:,:,0].max(axis=1)<=-.0499999)
        top=tri[mask];areas=area[mask]
        capacity=float(np.sum(areas*np.maximum(0.,self.rim_z-top[:,:,2].mean(axis=1)))*1e6)
        if not 3.6<capacity<4.4:
            raise RuntimeError(f"Unexpected measured spoon cavity: {capacity:.6f} mL")
        self.capacity_ml=capacity
        points=vertices[np.unique(faces[mask].reshape(-1))]
        # Top faces alone define the actual inner bowl; no nominal 4 mL fill.
        xy=np.round(points[:,:2],10)
        unique,inverse=np.unique(xy,axis=0,return_inverse=True)
        height=np.full(len(unique),-np.inf);np.maximum.at(height,inverse,points[:,2])
        interpolate=LinearNDInterpolator(unique,height)
        xs=np.linspace(-.0895,-.0505,30);ys=np.linspace(-.0137,.0137,22)
        x,y=np.meshgrid(xs,ys)
        floor=np.asarray(interpolate(x,y)).reshape(-1)
        xy=np.column_stack((x.reshape(-1),y.reshape(-1)))
        inside=np.isfinite(floor)&(floor<self.rim_z-.00003)
        self.columns=np.column_stack((xy[inside],floor[inside]))
        self.depth=self.rim_z-self.columns[:,2]
        self.area=(xs[1]-xs[0])*(ys[1]-ys[0])
        self.volume_factor=capacity/(self.area*self.depth.sum()*1e6)
        self.voxels=np.concatenate([self.columns+np.c_[np.zeros(len(self.depth)),np.zeros(len(self.depth)),self.depth*f]
                                    for f in (.125,.375,.625,.875)],axis=0)
        self.weights_ml=np.tile(self.area*self.depth*1e6*self.volume_factor/4,4)
        rim=points[(self.rim_z-points[:,2])<.00025]
        self.rim_points=rim if len(rim) else points

    def retained_ml(self,rotation):
        gravity_up=rotation.inv().apply(UP)
        if gravity_up[2]<=0:return 0.
        tilt=math.acos(float(np.clip(gravity_up[2],-1,1)))
        angle=max(0.,tilt-self.repose)
        xy=gravity_up[:2]
        normal=np.r_[xy/max(1e-12,np.linalg.norm(xy))*math.sin(angle),math.cos(angle)]
        level=float(np.min(self.rim_points@normal))
        height=(level-self.columns[:,:2]@normal[:2])/normal[2]-self.columns[:,2]
        return float(np.sum(np.clip(height,0,self.depth))*self.area*1e6*self.volume_factor)

    def _bed(self,rotation,grams):
        normal=rotation.inv().apply(UP)
        key=np.r_[normal,grams]
        if (self._bed_cache is not None and
                np.max(np.abs(key[:3]-self._bed_cache[0][:3]))<1.e-4 and
                abs(key[3]-self._bed_cache[0][3])<.0005):
            return self._bed_cache[1:]
        z=np.linspace(self.floor,self.mouth,128)
        r=np.interp(z,self.z,self.radius)
        horizontal=float(np.linalg.norm(normal[:2]))
        requested=max(0.,grams/self.bulk)*1e-6
        def volume(level):
            if horizontal<1.e-8:
                height=float(np.clip(level/normal[2],self.floor,self.mouth))
                nodes=np.r_[self.z[self.z<height],height]
                values=np.interp(nodes,self.z,self.radius)
                below=float(np.sum(np.pi*np.diff(nodes)*(values[:-1]**2+
                                  values[:-1]*values[1:]+values[1:]**2)/3))
                if normal[2]>0:return below
                total=float(np.sum(np.pi*np.diff(self.z)*(self.radius[:-1]**2+
                                self.radius[:-1]*self.radius[1:]+self.radius[1:]**2)/3))
                return total-below
            else:
                t=np.clip((level-normal[2]*z)/(horizontal*r),-1,1)
                area=r*r*(np.arcsin(t)+np.pi/2+t*np.sqrt(np.maximum(0,1-t*t)))
            return float(np.trapezoid(area,z))
        lo=float(np.min(normal[2]*z-horizontal*r))-.001
        hi=float(np.max(normal[2]*z+horizontal*r))+.001
        for _ in range(26):
            middle=(lo+hi)/2
            if volume(middle)<requested:lo=middle
            else:hi=middle
        level=(lo+hi)/2
        self._bed_cache=(key,normal,level)
        return normal,level

    def state(self,poses,grams,spoon_g=0.):
        p,r=poses["salt_stock"]
        normal,level=self._bed(r,grams)
        stopper_p,stopper_r=poses["salt_stock_stopper"]
        local=r.inv().apply(stopper_p-p)
        # Conservatively include the rotated plug and head; turning the stopper
        # upside down over the opening cannot falsely make that opening clear.
        corners=np.array([[x,y,z] for x in (-.0325,.0325) for y in (-.0325,.0325) for z in (0.,.044)])
        stopper_local=r.inv().apply(stopper_p+stopper_r.apply(corners)-p)
        lowest=float(stopper_local[:,2].min())
        opened=bool(lowest>self.mouth+.004 or np.linalg.norm(local[:2])>.060)
        self.last_state={"initial_g":self.initial_g,"remaining_g":float(grams),
                         "spoon_g":float(spoon_g),"picked_up_g":self.picked_up_g,
                         "bulk_density_g_ml":self.bulk,"volume_ml":float(grams/self.bulk),
                         "bed_plane_local_normal":normal.tolist(),"bed_plane_local_offset_m":float(level),
                         "bed_axis_height_m":float(level/normal[2]) if abs(normal[2])>.1 else None,
                         "mouth_z_m":self.mouth,"stopper_bottom_local_m":local.tolist(),
                         "stopper_lowest_envelope_z_m":lowest,
                         "mouth_open":opened,"measured_spoon_capacity_ml":self.capacity_ml,
                         "scoop_events":len(self.events)}
        return self.last_state

    def scoop(self,tick,poses,contents):
        if not {"salt_stock","salt_stock_stopper","spoon"}.issubset(poses):return
        source = contents["salt_stock"]
        spoon = contents["spoon"]
        stock_p, stock_r = poses["salt_stock"]
        spoon_p, spoon_r = poses["spoon"]
        center = spoon_p + spoon_r.apply([-.070, 0, .005])
        bowl_local = stock_r.inv().apply(center - stock_p)
        # Reject strokes whose entire bowl is outside the source envelope.
        if (bowl_local[2] < self.floor - .026 or bowl_local[2] > self.mouth + .026
                or np.linalg.norm(bowl_local[:2]) > self.radius.max() + .026):
            self.previous = None
            return
        state = self.state(poses, source.solid, spoon.solid)
        world = spoon_p + spoon_r.apply(self.voxels)
        local = stock_r.inv().apply(world - stock_p)
        normal=np.asarray(state["bed_plane_local_normal"]);level=state["bed_plane_local_offset_m"]
        radial=np.linalg.norm(local[:,:2],axis=1)
        mask=(local[:,2]>self.floor+.00015)&(local[:,2]<self.mouth)&(
            radial<np.interp(local[:,2],self.z,self.radius)-.00015)&(local@normal<level-.00015)
        previous=self.previous
        self.previous=(mask.copy(),center.copy(),spoon_r)
        if previous is None or not state["mouth_open"] or source.solid<=0:return
        travel=float(np.linalg.norm(center-previous[1]))
        angular=float((spoon_r*previous[2].inv()).magnitude())*.020
        if travel+angular<.000002:return
        newly_inside=mask&~previous[0]
        swept_ml=float(self.weights_ml[newly_inside].sum())
        retained=self.retained_ml(spoon_r)
        room=max(0.,retained*self.bulk-spoon.solid)
        grams=min(source.solid,room,swept_ml*self.bulk)
        if grams<=1.e-9:return
        source.solid-=grams;spoon.solid+=grams;self.picked_up_g+=grams
        self.events.append({"event":"salt_scoop","tick":int(tick),"source":"salt_stock","receiver":"spoon",
                            "g":float(grams),"swept_cavity_ml":swept_ml,"retaining_capacity_ml":retained,
                            "bowl_center_world_m":center.tolist(),"travel_m":travel,"angular_sweep_m":angular,
                            "source_remaining_g":float(source.solid),"spoon_g":float(spoon.solid)})
