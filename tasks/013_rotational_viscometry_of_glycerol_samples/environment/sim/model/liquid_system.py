"""Advance the particle liquid and the free surface from the measured PhysX poses."""

from __future__ import annotations

import math

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .dimensions import BEAKER_FLOOR, BEAKER_INNER_RADIUS, ROTOR_LENGTH
from .fluid import CupLiquid, FluidMaterial, GRAVITY, MEASURING_RADIUS
from .liquid_visual import OpticalSurface
from .surface import CupSurface, WET_SECTIONS

LABELS = ("A", "B", "Rinse")
ROTOR = "/World/Viscometer/Model/Rotor"
REST_ROTOR = (0., 0., .26, 0., 0., 0., 1.)


def translation(matrix):
    return np.asarray(matrix.ExtractTranslation(),dtype=float)


def attitude(matrix):
    rotation=matrix.ExtractRotationQuat()
    return Rotation.from_quat([*rotation.GetImaginary(),rotation.GetReal()])


def sample_material(spec, cfg):
    return FluidMaterial.from_solution(spec["glycerol_mass_fraction"],cfg["process"]["temperature_c"])


def capillarity(spec):
    return spec.get("surface_tension_n_m",.07197-.0091*spec["glycerol_mass_fraction"])


class State:
    def __init__(self,spec,material,solver_cfg,device,seed,surface_frequency):
        self.solver=CupLiquid(material,spec["volume_ml"],solver_cfg,device,seed)
        self.surface=CupSurface(material,spec["volume_ml"],capillarity(spec),self.solver.dt)
        self.last_cup=None
        self.last_rel=None
        self.last_cup_velocity=np.zeros(3)
        self.last_cup_angular=np.zeros(3)
        self.cup_acceleration=np.zeros(3)
        self.angular_acceleration=np.zeros(3)
        self.awake=False
        self.quiet_time=0.
        self.coherent_velocity=np.zeros((8,3))
        self.coherent_speed=0.
        self.peak_solver_speed=0.
        self.max_load=0.
        self.max_torque=0.
        self.spilled=0
        self.liquid_supported=True
        self.rest_count=0
        self.max_wake_s=0.
        self.awake_since=0.
        self.lowest_level=self.highest_level=self.surface.level
        self.surface_interval=max(1,round(1./(surface_frequency*self.solver.dt)))

    def observe_particles(self, sample_dt, spin):
        pos=self.solver.positions_m()
        vel=self.solver.velocity.numpy()
        if not np.isfinite(pos).all() or not np.isfinite(vel).all():
            raise RuntimeError("The liquid solve produced a non-finite particle state.")
        radius2=np.einsum('ij,ij->i',pos[:,:2],pos[:,:2])
        escaped=radius2>(BEAKER_INNER_RADIUS+.008)**2
        self.spilled=max(self.spilled,int(np.count_nonzero(escaped)))
        inside=radius2<.034**2
        # Stop solving a spilled cup before out-of-domain particles overwhelm the spatial hash.
        particles_left_domain=np.any(np.abs(pos[escaped])>1.)
        if not np.any(inside) or particles_left_domain:
            self.liquid_supported=False
            return
        probe=pos[inside]
        velocity=vel[inside]
        cells=(probe[:,0]>0.).astype(int)+2*(probe[:,1]>0.)+4*(probe[:,2]>.5*self.surface.nominal_level)
        count=np.bincount(cells,minlength=8)
        sums=np.column_stack([np.bincount(cells,weights=u,minlength=8) for u in velocity.T])
        group=np.divide(sums,count[:,None],out=np.zeros_like(sums),where=count[:,None]>0)
        self.coherent_velocity+=(-math.expm1(-sample_dt/.24))*(group-self.coherent_velocity)
        self.coherent_speed=float(np.sqrt(np.mean(np.sum(self.coherent_velocity**2,axis=1))))
        rms=float(np.sqrt(np.mean(np.sum(velocity**2,axis=1))))
        self.peak_solver_speed=max(self.peak_solver_speed,rms)
        self.surface.update_swirl(pos,vel,spin)

    def step(self,cup_m,rotor_m):
        if not self.liquid_supported:
            return np.zeros(6),0.
        c=translation(cup_m)
        cr=attitude(cup_m)
        rel=rotor_m*cup_m.GetInverse()
        pos=translation(rel)
        rr=attitude(rel)
        dt=self.solver.dt
        cv=np.zeros(3)
        ca=np.zeros(3)
        v=np.zeros(3)
        w=np.zeros(3)
        if self.last_cup is not None:
            old_c,old_cr=self.last_cup
            old_pos,old_rr=self.last_rel
            cv=(c-old_c)/dt
            ca=(cr*old_cr.inv()).as_rotvec()/dt
            v=(pos-old_pos)/dt
            w=(rr*old_rr.inv()).as_rotvec()/dt
        self.last_cup=(c,cr)
        self.last_rel=(pos,rr)
        # Differentiate the measured cup motion with a short noise filter.
        # This is the same inertial load used by both liquid solvers.
        factor=min(dt/.075,1.)
        self.cup_acceleration+=(np.clip((cv-self.last_cup_velocity)/dt,-12.,12.)-self.cup_acceleration)*factor
        self.angular_acceleration+=(np.clip((ca-self.last_cup_angular)/dt,-22.,22.)-self.angular_acceleration)*factor
        self.last_cup_velocity=cv
        self.last_cup_angular=ca
        axis=rr.apply([0.,0.,1.])
        tip=pos-ROTOR_LENGTH*axis
        radius=float(np.linalg.norm(tip[:2]))
        near=tip[2]<self.surface.level+self.solver.h+.004 and radius<BEAKER_INNER_RADIUS+.012
        contained=near and radius<BEAKER_INNER_RADIUS-MEASURING_RADIUS
        moving=(np.linalg.norm(cv)>.0015 or np.linalg.norm(ca)>.023 or
                np.linalg.norm(self.cup_acceleration)>.027)
        gravity=cr.inv().apply(np.array([0.,0.,-GRAVITY])-self.cup_acceleration)
        self.surface.step(gravity,pos,axis,contained)
        self.lowest_level=min(self.lowest_level,self.surface.level)
        self.highest_level=max(self.highest_level,self.surface.level)
        if near or moving:
            self.quiet_time=0.
            if not self.awake:
                self.awake=True
                self.awake_since=self.surface.time
        if not self.awake:
            return np.zeros(6),0.
        self.max_wake_s=max(self.max_wake_s,self.surface.time-self.awake_since)
        local=self.solver.step(np.r_[pos,rr.as_quat()],np.r_[v,w],tuple(gravity),
                               cup_angular=tuple(cr.inv().apply(ca)),
                               cup_euler=tuple(cr.inv().apply(self.angular_acceleration)))
        if self.solver.steps%self.surface_interval==0:
            sample_dt=self.surface_interval*dt
            angular=float(np.dot(w,axis))
            rotating=contained and radius<.008 and (abs(angular)>.25 or np.linalg.norm(self.surface.swirl)>1.e-5)
            self.observe_particles(sample_dt,rotating)
            if not self.liquid_supported:
                return np.zeros(6),0.
            calm=(not near and not moving and self.coherent_speed<.003 and
                  self.surface.wave_m<self.surface.coherent_rest_m)
            self.quiet_time=self.quiet_time+sample_dt if calm else 0.
            if self.quiet_time>=.55:
                self.awake=False
                self.rest_count+=1
        # Hydrostatic pressure is split from the dynamic pressure impulses.
        # Integrate the buoyancy of the wetted shaft and measuring cylinder.
        if contained:
            level=self.surface.height_near(tip[:2]) if radius>.006 else self.surface.level
            wet_length=np.clip((level-pos[2])/max(.2,axis[2]),-ROTOR_LENGTH,0.)
            for low,high,section_radius in WET_SECTIONS:
                length=max(0.,min(wet_length,high)-low)
                if length:
                    displaced=math.pi*section_radius**2*length
                    force=-self.solver.material.density_kg_m3*displaced*gravity
                    local[:3]+=force
                    local[3:]+=np.cross(axis*(low+.5*length),force)
        result=np.r_[cr.apply(local[:3]),cr.apply(local[3:])]
        self.max_load=max(self.max_load,float(np.linalg.norm(result[:3])))
        axial=float(np.dot(self.solver.last_wrench[1,3:],axis))
        self.max_torque=max(self.max_torque,abs(axial))
        return result,axial


class LiquidSystem:
    def __init__(self,stage,cfg,gpu):
        self.stride=cfg["physics_hz"]//cfg["fluid"]["frequency_hz"]
        if self.stride<1 or self.stride*cfg["fluid"]["frequency_hz"]!=cfg["physics_hz"]:
            raise ValueError("Liquid frequency must divide the PhysX frequency.")
        self.tick=0
        self.buckets={}
        self.axial=dict.fromkeys(LABELS,0.)
        self.filtered=np.zeros(6)
        self.meshes={}
        p=stage.GetPrimAtPath(ROTOR)
        loads=PhysxSchema.PhysxForceAPI.Apply(p)
        loads.CreateModeAttr("force")
        loads.CreateWorldFrameEnabledAttr(True)
        self.force=loads.CreateForceAttr(Gf.Vec3f(0))
        self.torque=loads.CreateTorqueAttr(Gf.Vec3f(0))
        self.com=np.asarray(UsdPhysics.MassAPI(p).GetCenterOfMassAttr().Get(),dtype=float)
        for i,label in enumerate(LABELS):
            spec=cfg["instruments"][label]
            material=sample_material(spec,cfg)
            state=State(spec,material,cfg["fluid"],f"cuda:{gpu}",cfg["seed"]+i,cfg["cameras"]["fps"])
            for _ in range(round(cfg["fluid"]["initial_settle_s"]/state.solver.dt)):
                state.solver.step(REST_ROTOR,(0.,)*6,collect=False)
            state.observe_particles(0.,False)
            if not state.liquid_supported:
                raise RuntimeError(f"Initial liquid support is missing in beaker {label}.")
            self.buckets[label]=state
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/Cup{label}/Solution"))
            self.meshes[label]=OpticalSurface(mesh,state.surface,spec.get("meniscus_m",.00065))
        print("FLUID_INIT",self.summary(),flush=True)

    def step(self,transform):
        self.tick+=1
        if self.tick%self.stride:
            return
        rotor=transform(ROTOR)
        loads=np.zeros(6)
        for label,state in self.buckets.items():
            wrench,axial=state.step(transform(f"/World/Cup{label}"),rotor)
            loads+=wrench
            self.axial[label]=axial
        loads[3:]-=np.cross(attitude(rotor).apply(self.com),loads[:3])
        weight=1.-math.exp(-self.buckets["A"].solver.dt/.030)
        self.filtered+=weight*(loads-self.filtered)
        self.force.Set(Gf.Vec3f(*self.filtered[:3]))
        self.torque.Set(Gf.Vec3f(*self.filtered[3:]))

    def sample_surface_z(self,label,cup_m,mark_xyz):
        cup=self.buckets[label]
        if not cup.liquid_supported:
            return float(cup_m.Transform(Gf.Vec3d(0.,0.,BEAKER_FLOOR))[2])
        surf=cup.surface
        mark_local=cup_m.GetInverse().Transform(Gf.Vec3d(*mark_xyz))
        xy=np.array(mark_local[:2])
        level=surf.level
        if label=="Rinse" and np.linalg.norm(xy)<.033:
            level=surf.height_near(xy)
        return float(cup_m.Transform(Gf.Vec3d(*xy,level))[2])

    def visible(self):
        for name,mesh in self.meshes.items():
            if self.buckets[name].liquid_supported:
                mesh.update()
            else:
                UsdGeom.Imageable(mesh.mesh.GetPrim()).MakeInvisible()

    def summary(self):
        return {name:{
            "density_kg_m3":s.solver.material.density_kg_m3,
            "input_viscosity_pa_s":s.solver.material.viscosity_pa_s,
            "surface_tension_N_m":s.surface.capillary_length**2*s.solver.material.density_kg_m3*GRAVITY,
            "liquid_volume_ml":round(s.solver.volume_m3*1.e6,4),
            "particles":s.solver.count,"solved_steps":s.solver.steps,"fluid_hz":1./s.solver.dt,
            "max_spilled_particles":s.spilled,
            "liquid_supported":s.liquid_supported,
            "last_surface_height_m":s.surface.level,
            "lowest_surface_height_m":s.lowest_level,
            "highest_surface_height_m":s.highest_level,
            "peak_wave_envelope_m":s.surface.peak_wave_m,
            "final_wave_envelope_m":s.surface.wave_m,
            "last_wave_over_70um_s":s.surface.last_wave_over_tolerance_s,
            "bulk_rest_count":s.rest_count,
            "longest_bulk_active_s":s.max_wake_s,
            "peak_interior_speed_rms_m_s":s.peak_solver_speed,
            "maximum_spindle_load_N":s.max_load,
            "maximum_viscous_spindle_torque_Nm":s.max_torque,
        } for name,s in self.buckets.items()}
