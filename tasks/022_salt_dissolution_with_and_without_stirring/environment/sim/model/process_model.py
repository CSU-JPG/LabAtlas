"""Aggregate salt transport with true-scale fine-crystal PointInstancer visuals.

256 mass parcels per dose drive geometry-based flow, flight and deposition. Each
parcel represents 168 about-0.4mm crystals; no large parcel is rendered as one grain.
This is an illustrative material model, not calibrated granular/fluid chemistry.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Vt, UsdGeom, UsdShade
from . import scene
GROUPS=scene.GROUPS
COUNT=256
FINE_PER_PARCEL=168
DENSITY_G_M3=2160000.

def rotation(q):return Rotation.from_quat(np.roll(np.asarray(q),-1))
def vt_vec3(values):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(values,dtype=np.float32))
@lru_cache(maxsize=4)
def fine_source_layout(count=COUNT*FINE_PER_PARCEL):
    """A loose fine-crystal bed about 9.5mm high for the approved 6g fill."""
    spacing=.00048;axis=np.arange(-.0127,.0127001,spacing);x,y=np.meshgrid(axis,axis);xy=np.column_stack([x.ravel(),y.ravel()]);xy=xy[np.linalg.norm(xy,axis=1)<.0127]
    rng=np.random.default_rng(1457);rng.shuffle(xy)
    layers=math.ceil(count/len(xy));points=np.tile(np.c_[xy,np.zeros(len(xy))],(layers,1))[:count]
    points[:,2]=.0025+.000201+np.repeat(np.arange(layers)*spacing,len(xy))[:count]
    return points
def grain_layout(count=COUNT):
    """Unrendered mass-parcel centres of the physical-scale fine source bed."""
    return fine_source_layout(count*FINE_PER_PARCEL).reshape(count,FINE_PER_PARCEL,3).mean(axis=1)
def fine_cluster():
    x,y,z=np.meshgrid(np.arange(7)-3,np.arange(6)-2.5,np.arange(4)-1.5,indexing="ij")
    return np.column_stack([x.ravel(),y.ravel(),z.ravel()])*.00050
def deposit_layout(count=2*COUNT,floor=.004):
    axis=np.arange(-.030,.03001,.0036);x,y=np.meshgrid(axis,axis);xy=np.column_stack([x.ravel(),y.ravel()]);xy=xy[np.linalg.norm(xy,axis=1)<.030]
    rng=np.random.default_rng(234);rng.shuffle(xy);layers=math.ceil(count/len(xy));points=np.tile(np.c_[xy,np.zeros(len(xy))],(layers,1))[:count]
    points[:,2]=floor+.00096+np.repeat(np.arange(layers)*.00192,len(xy))[:count]
    return points

def create_visuals(stage,meta):
    parent=scene.BASE+"/Salt";stage.DefinePrim(parent,"Xform")
    saltmat=scene.material(stage,parent+"/CrystalMaterial",[.96,.96,.92],.47)
    cube=UsdGeom.Cube.Define(stage,parent+"/Prototype");cube.CreateSizeAttr().Set(1.);UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(saltmat);cube.CreatePurposeAttr().Set("render")
    total=COUNT*FINE_PER_PARCEL;edge=(meta["experiment"]["salt_mass_g"]/total/DENSITY_G_M3)**(1/3)
    rng=np.random.default_rng(116);angles=rng.uniform(-3.,3.,(total,3));quats=np.roll(Rotation.from_euler("xyz",angles,degrees=True).as_quat(),1,axis=1).astype(np.float16)
    for group in GROUPS:
        pi=UsdGeom.PointInstancer.Define(stage,parent+"/"+group);pi.CreatePrototypesRel().SetTargets([cube.GetPath()]);pi.CreateProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(np.zeros(total,dtype=np.int32)))
        positions=np.asarray(meta["objects"][group+"_dose"]["home_position_m"])+fine_source_layout(total);pi.CreatePositionsAttr().Set(vt_vec3(positions));pi.CreateScalesAttr().Set(vt_vec3(np.full((total,3),edge)))
        pi.CreateOrientationsAttr().Set(Vt.QuathArray.FromNumpy(quats))
    meta["salt_visuals"]={g:parent+"/"+g for g in GROUPS}
    source=fine_source_layout(total)
    meta["process_model"].update(grain_count_per_dose=total,each_grain_mass_g=meta["experiment"]["salt_mass_g"]/total,parcel_count_per_dose=COUNT,visual_grains_per_parcel=FINE_PER_PARCEL,visual_grain_count_per_dose=total,visual_grain_edge_m=edge,each_parcel_mass_g=meta["experiment"]["salt_mass_g"]/COUNT,each_visual_grain_mass_g=meta["experiment"]["salt_mass_g"]/total,source_bed_height_m=float(np.ptp(source[:,2])+edge),source_bed_radius_m=.013,visual_method="true-scale fine crystals, NumPy vectorization and VtArray.FromNumpy only at render sync",deposition_model="finite underwater settling and bounded lateral spreading of mass parcels to a loose bed; not grain-contact or fluid simulation",dissolution_rates_per_s={"base":meta["experiment"]["dissolution_base_rate_per_s"],"stir":meta["experiment"]["dissolution_stir_rate_per_s"]},dissolution_calibrated=False,fine_stream_model="fine grains distributed across a gravity-aligned parcel extent; no visible coarse parcel geometry")

class ProcessModel:
    def __init__(self,runtime):
        self.runtime=runtime;self.meta=runtime.meta;self.mass=float(self.meta["experiment"]["salt_mass_g"])/COUNT;self.local=grain_layout();self.rng=np.random.default_rng(475)
        self.status={g:np.zeros(COUNT,dtype=np.int8) for g in GROUPS}
        self.positions={g:np.zeros((COUNT,3)) for g in GROUPS};self.velocities={g:np.zeros((COUNT,3)) for g in GROUPS};self.targets={g:np.full(COUNT,-1,dtype=int) for g in GROUPS}
        self.remaining_mass={g:np.full(COUNT,self.mass) for g in GROUPS};self.received={g:0. for g in GROUPS};self.dissolved={g:0. for g in GROUPS};self.credit={g:0. for g in GROUPS};self.pour={};self.first_salt_s={g:None for g in GROUPS};self.fully_dissolved_s={g:None for g in GROUPS};self.stir_speed={g:0. for g in GROUPS}
        self.rod_tip_immersed = {}
        self.deposit_points={g:deposit_layout(floor=self.meta["objects"][g+"_beaker"]["inner_floor_local_m"]) for g in GROUPS};self.deposit_count={g:0 for g in GROUPS};self.deposit_slot={g:np.full(COUNT,-1,dtype=int) for g in GROUPS}
        self.owners=np.repeat(np.arange(COUNT),FINE_PER_PARCEL);self.fine_local=fine_source_layout();self.fine_offsets=np.tile(fine_cluster(),(COUNT,1));self.update(0.)
    def _dose_geometry(self,g,state):
        obj=state[g+"_dose"];info=self.meta["objects"][g+"_dose"];p=np.asarray(obj["position_m"]);r=rotation(obj["quaternion_wxyz"]);up=r.apply([0,0,1]);angle=float(np.arccos(np.clip(up[2],-1,1)))
        down=r.inv().apply([0,0,-1]);radial=down.copy();radial[2]=0;radial/=max(1e-9,np.linalg.norm(radial));local_rim=np.array(info["opening_local_m"])+radial*info["opening_radius_m"]
        rim=p+r.apply(local_rim);opening=p+r.apply(info["opening_local_m"]);target=state[g+"_beaker"];target_info=self.meta["objects"][g+"_beaker"];tp=np.asarray(target["position_m"]);tr=rotation(target["quaternion_wxyz"]);mouth=tp+tr.apply(target_info["opening_local_m"])
        self.pour[g]={"pour_angle_deg":float(np.rad2deg(angle)),"opening_world_m":opening.tolist(),"lowest_rim_world_m":rim.tolist(),"opening_normal_world":up.tolist(),"above_target":bool(np.linalg.norm(rim[:2]-mouth[:2])<target_info["opening_radius_m"] and rim[2]>mouth[2]),"clearance_m":float(rim[2]-mouth[2]),"horizontal_offset_m":float(np.linalg.norm(rim[:2]-mouth[:2])),"target_opening_world_m":mouth.tolist()}
        return angle,p,r,local_rim,rim,radial

    def update(self,dt):
        state=self.runtime.object_states();rod=state["rod"];rr=rotation(rod["quaternion_wxyz"]);rp=np.asarray(rod["position_m"]);ends=rr.apply(self.meta["objects"]["rod"]["endpoints_local_m"])+rp;tip=ends[np.argmin(ends[:,2])]
        tip_velocity=np.asarray(rod["linear_velocity_mps"])+np.cross(np.asarray(rod["angular_velocity_radps"]),tip-rp)
        for g in GROUPS:
            bi=self.meta["objects"][g+"_beaker"];bp=np.asarray(state[g+"_beaker"]["position_m"]);br=rotation(state[g+"_beaker"]["quaternion_wxyz"]);lt=br.inv().apply(tip-bp);immersed=(np.linalg.norm(lt[:2])<bi["opening_radius_m"]-.003 and bi["inner_floor_local_m"]<lt[2]<bi["water_level_local_m"])
            self.rod_tip_immersed[g] = immersed
            self.stir_speed[g]=float(np.linalg.norm(tip_velocity[:2])) if immersed else 0.
        for source in GROUPS:
            st=self.status[source];pos=self.positions[source];vel=self.velocities[source];angle,p,r,lrim,rim,radial=self._dose_geometry(source,state);ids=np.flatnonzero(st==0)
            if len(ids):pos[ids]=p+r.apply(self.local[ids])
            if dt>0 and angle>math.radians(58) and len(ids):
                flux=COUNT*min(5.,max(0.,(angle-math.radians(58))/math.radians(42))*3.)
                self.credit[source]+=dt*flux;n=min(len(ids),int(self.credit[source]));self.credit[source]-=n
                if n:
                    order=ids[np.argsort(self.local[ids,2])[::-1]];chosen=order[:n];st[chosen]=1;tangent=np.cross([0,0,1],radial)
                    lateral=(chosen%3-1)*.0040;inward=.0025+((chosen//3)%2)*.0030
                    offset=lateral[:,None]*tangent-inward[:,None]*radial
                    pos[chosen]=p+r.apply(lrim+offset)
                    obj=state[source+"_dose"];vel[chosen]=np.asarray(obj["linear_velocity_mps"])+np.cross(np.asarray(obj["angular_velocity_radps"]),pos[chosen]-p)+[0,0,-.025]
            flight=np.flatnonzero(st==1)
            if dt>0 and len(flight):
                old=pos[flight].copy();vel[flight,2]-=9.81*dt;pos[flight]+=vel[flight]*dt
                for j,index in enumerate(flight):
                    for ti,target in enumerate(GROUPS):
                        bi=self.meta["objects"][target+"_beaker"];bp=np.asarray(state[target+"_beaker"]["position_m"]);br=rotation(state[target+"_beaker"]["quaternion_wxyz"]);local=br.inv().apply(pos[index]-bp);before=br.inv().apply(old[j]-bp)
                        if self.targets[source][index]<0 and before[2]>=bi["rim_z_m"]>local[2] and np.linalg.norm(local[:2])<bi["opening_radius_m"]-.002:self.targets[source][index]=ti
                        if self.targets[source][index]==ti:
                            radius=np.linalg.norm(local[:2])
                            if radius>bi["opening_radius_m"]-.002:local[:2]*=(bi["opening_radius_m"]-.002)/radius;pos[index]=bp+br.apply(local);vel[index,:2]*=-.12
                            if local[2]<=bi["water_level_local_m"]:
                                st[index]=2;self.deposit_slot[source][index]=self.deposit_count[target];self.deposit_count[target]+=1;vel[index]=0.;self.received[target]+=self.mass
                                if self.first_salt_s[target] is None:self.first_salt_s[target]=self.runtime.steps*scene.DT
                                break
                    if st[index]==1 and pos[index,2]<self.meta["task_frame_translation_m"][2]+.001:
                        st[index]=3;pos[index,2]=self.meta["task_frame_translation_m"][2]+.001;vel[index]=0
            for ti,target in enumerate(GROUPS):
                wet=np.flatnonzero((st==2)&(self.targets[source]==ti))
                if dt>0 and len(wet):
                    bp=np.asarray(state[target+"_beaker"]["position_m"]);br=rotation(state[target+"_beaker"]["quaternion_wxyz"]);desired=bp+br.apply(self.deposit_points[target][self.deposit_slot[source][wet]])
                    delta=desired-pos[wet];horizontal=delta[:,:2]*(1-math.exp(-dt/.22));length=np.linalg.norm(horizontal,axis=1);horizontal*=np.minimum(1.,.040*dt/np.maximum(length,1e-12))[:,None]
                    pos[wet,:2]+=horizontal;pos[wet,2]+=np.clip(delta[:,2],-.035*dt,.035*dt)
                    exp=self.meta["experiment"];k=exp["dissolution_base_rate_per_s"]+exp["dissolution_stir_rate_per_s"]*min(1.,self.stir_speed[target]/.12)
                    loss=self.remaining_mass[source][wet]*(1-math.exp(-k*dt));self.remaining_mass[source][wet]-=loss;self.dissolved[target]+=float(loss.sum())
        for group in GROUPS:
            self.runtime.update_contents_mass(group+"_dose",float(np.count_nonzero(self.status[group]==0)*self.mass));self.runtime.update_contents_mass(group+"_beaker",self.received[group])
        initial=float(self.meta["experiment"]["salt_mass_g"])
        for g in GROUPS:
            if self.received[g]>=.995*initial and self.received[g]-self.dissolved[g]<.001*initial and self.fully_dissolved_s[g] is None:self.fully_dissolved_s[g]=self.runtime.steps*scene.DT

    def state(self):
        doses={};beakers={};flight=0.;spill=0.;objects=self.runtime.object_states()
        for g in GROUPS:
            st=self.status[g];doses[g]={"remaining_g":float(np.count_nonzero(st==0)*self.mass),**self.pour[g]};flight+=float(np.count_nonzero(st==1)*self.mass);spill+=float(np.count_nonzero(st==3)*self.mass)
            info=self.meta["objects"][g+"_beaker"];obj=objects[g+"_beaker"];r=rotation(obj["quaternion_wxyz"]);p=np.asarray(obj["position_m"]);level=p+r.apply([0,0,info["water_level_local_m"]])
            beakers[g]={"water_level_m":float(level[2]),"water_volume_ml":info["water_volume_ml"],"temperature_c":info["temperature_c"],"received_g":float(self.received[g]),"undissolved_g":float(self.received[g]-self.dissolved[g]),"dissolved_g":float(self.dissolved[g]),"first_salt_s":self.first_salt_s[g],"fully_dissolved_s":self.fully_dissolved_s[g],"rod_tip_speed_mps":self.stir_speed[g],"opening_world_m":(p+r.apply(info["opening_local_m"])).tolist(),"inner_floor_world_z_m":float((p+r.apply([0,0,info["inner_floor_local_m"]]))[2])}
        accounted=sum(x["remaining_g"] for x in doses.values())+flight+spill+sum(self.received.values());total=2*float(self.meta["experiment"]["salt_mass_g"])
        return {"doses":doses,"beakers":beakers,"material":{"in_flight_g":flight,"spilled_g":spill,"total_g":total,"accounted_g":accounted,"mass_error_g":accounted-total}}
    def sync_visuals(self):
        state=self.runtime.object_states();edge=(self.mass/FINE_PER_PARCEL/DENSITY_G_M3)**(1/3)
        for g in GROUPS:
            instancer=UsdGeom.PointInstancer(self.runtime.stage.GetPrimAtPath(self.meta["salt_visuals"][g]));offsets=self.fine_offsets.copy();flying=self.status[g][self.owners]==1;offsets[flying,2]*=3.;positions=self.positions[g][self.owners]+offsets;at_source=self.status[g][self.owners]==0
            body=state[g+"_dose"];r=rotation(body["quaternion_wxyz"]);positions[at_source]=r.apply(self.fine_local[at_source])+body["position_m"]
            instancer.GetPositionsAttr().Set(vt_vec3(positions));scale=edge*np.cbrt(np.maximum(self.remaining_mass[g],1e-15)/self.mass)[self.owners];instancer.GetScalesAttr().Set(vt_vec3(np.repeat(scale[:,None],3,axis=1)))

