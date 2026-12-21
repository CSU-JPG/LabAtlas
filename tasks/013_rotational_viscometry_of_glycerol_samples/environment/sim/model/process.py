"""DVE electronics, coupled flow observations, and independent validation."""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

from .dimensions import (
    BEAKER_HEIGHT, CARRIER_FLOOR, COUPLER_SEAM, HEAD_HIGH, PANEL_ANGLE, ROTOR_MARK, ROTOR_TIP,
    ROTOR_TOP, SLEEVE_TRAVEL, SLEEVE_DETENT_RATE_N_M, SLEEVE_DETENT_LIMIT_N, fill_height, panel_point, KEY_CENTER_UV,
)
from .scene import LABELS, ROBOT, VISC, cup_path
from .display import LCD, set_lcd
from .liquid_system import LiquidSystem
from .power import connected, update_power_visual

MODEL=VISC+"/Model"
MECH=VISC+"/Mechanism"
KEY_OFFSET=np.asarray(panel_point(*KEY_CENTER_UV,.0036))
NORMAL=np.array([0,-math.cos(PANEL_ANGLE),math.sin(PANEL_ANGLE)])
ROTOR_MARK_LOCAL=ROTOR_MARK-ROTOR_TOP
ROTOR_TIP_LOCAL=ROTOR_TIP-ROTOR_TOP

def position(matrix):
    return np.asarray(matrix.ExtractTranslation(),dtype=float)

class Contacts:
    """The callback sees actual PhysX collision reports, independent of the expert."""
    def __init__(self):
        from omni.physx import get_physx_simulation_interface
        self.cache={}
        self.by_device={}
        self.arm_collisions={}
        self.contacts_detail={}
        self.subscription=get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def clear(self):
        self.by_device.clear()
        self.contacts_detail.clear()

    def path(self,key):
        if key not in self.cache:
            self.cache[key]=str(PhysicsSchemaTools.intToSdfPath(key))
        return self.cache[key]

    def read(self,headers,data):
        for h in headers:
            a,b=self.path(h.actor0),self.path(h.actor1)
            if b.startswith(ROBOT):
                a,b=b,a
            if not a.startswith(ROBOT) or b.startswith(ROBOT) or not h.num_contact_data:
                continue
            values=(data[k].impulse for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
            impulse=sum(math.hypot(v.x,v.y,v.z) for v in values)
            collider=self.path(h.collider1 if b==self.path(h.actor1) else h.collider0)
            detail=f"{a.rsplit('/',1)[-1]} -> {collider.rsplit('/',1)[-1]}"
            if impulse>.007:
                self.contacts_detail[detail]=max(impulse,self.contacts_detail.get(detail,0))
            self.by_device[b]=self.by_device.get(b,0.0)+impulse
            if "Gripper" not in a and impulse>.008:
                self.arm_collisions[b]=max(impulse,self.arm_collisions.get(b,0.0))

    def on(self,path):
        return any(k.startswith(path) for k in self.by_device)

class Instrument:
    def __init__(self,stage,cfg,contacts,visual=False,gpu=0):
        self.stage=stage
        self.cache=UsdGeom.XformCache()
        self.cfg=cfg["process"]
        self.scene=cfg["scene"]
        self.contacts=contacts
        self.visual=visual
        self.power=cfg["power"]
        self.power_connected=connected(stage,self.power)
        self.cable_anchor=None
        if not self.power_connected:
            raise RuntimeError("The DVE has no seated power connection to the selected lab outlet.")
        self.display_mesh=UsdGeom.Mesh(stage.GetPrimAtPath(LCD))
        self.clock=0.0
        self.motor=False
        self.key_armed=True
        self.key_release_s=0.0
        self.rpm=0.0
        self.rpm_nominal=self.cfg["motor_rpm"]
        self.rotor_catch=UsdPhysics.Joint(stage.GetPrimAtPath(MECH+"/CouplerCatch")).GetJointEnabledAttr()
        self.slide=UsdPhysics.Joint(stage.GetPrimAtPath(MECH+"/OpenedInterlock")).GetJointEnabledAttr()
        self.motor_drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(MECH+"/Motor"),"angular")
        self.detent_forces=[]
        for name in ("Sleeve","Shaft"):
            spring=PhysxSchema.PhysxForceAPI.Apply(stage.GetPrimAtPath(MODEL+"/"+name))
            spring.CreateModeAttr("force")
            spring.CreateWorldFrameEnabledAttr(False)
            self.detent_forces.append(spring.CreateForceAttr(Gf.Vec3f(0)))
        self.cup_heights={n:fill_height(cfg["instruments"][n]["volume_ml"]) for n in LABELS}
        self.samples_initial={n:position(self.transform(cup_path(n))) for n in LABELS}
        self.fluid=LiquidSystem(stage,cfg,gpu)
        self.torque_samples=deque(maxlen=round(self.cfg["torque_average_s"]*cfg["fluid"]["frequency_hz"]))
        self.last_display_t=-1.
        self.range_cp=self.cfg["serial_plate_range_constant"]/self.rpm_nominal
        self.last_quat=self.transform(MODEL+"/Shaft").ExtractRotationQuat()
        self.last_wheel=self.transform(MODEL+"/Knob").ExtractRotationQuat()
        self.wheel_angle=0.0
        self.peak_key_travel=0.0
        self.active_plate=None
        self.readings={}
        self.events=[]
        self.steady=0.0
        self.wash=0.0
        self.drain=0.0
        self.wash_completed=False
        self.wash_travel=0.0
        self.previous_wash_point=None
        self.clamp_mode="closed"
        self.screen="Ready"
        self.prev_cup_xyz=self.samples_initial.copy()
        self.max_tilt={n:0.0 for n in LABELS}
        self.max_drift={n:0.0 for n in LABELS}
        self.last=self.sample(1/cfg["physics_hz"],initial=True)

    def transform(self,path):
        return self.cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))

    def event(self,name,**details):
        evt={"event":name,"sim_time_s":round(self.clock,6),**details}
        self.events.append(evt)
        print("EVENT",name,round(self.clock,3),details,flush=True)

    def set_display(self,new,reading=None):
        if new==self.screen and (reading is None or self.clock-self.last_display_t<.25):
            return
        self.screen=new
        self.last_display_t=self.clock
        if self.visual:
            top=f"{reading['apparent_viscosity_cp']:.1f} cP" if reading else "--- cP"
            percentage=f"{reading['torque_percent']:.1f}%" if reading else "--%"
            speed=f"{self.rpm_nominal:g}RPM" if self.motor else f"{self.rpm_nominal:g}OFF"
            set_lcd(self.display_mesh,top,f"{speed}  {percentage}  s{self.cfg['spindle_code']:02d}")

    def motor_key_pressed(self, depth, dt):
        if not self.key_armed:
            # A short mechanical rebound cannot rearm the switch.
            self.key_release_s = self.key_release_s + dt if depth < self.cfg["key_reset_travel_m"] else 0.0
            self.key_armed = self.key_release_s >= .050
            return False
        if (self.power_connected and depth > self.cfg["key_edge_travel_m"]
                and self.contacts.on(MODEL + "/MotorKey")):
            self.key_armed = False
            self.key_release_s = 0.0
            return True
        return False

    def torque_reading(self):
        torque=float(np.mean(self.torque_samples))
        full_scale=self.cfg["transducer_full_scale_Nm"]
        return {"apparent_viscosity_cp":self.range_cp*torque/full_scale,
                "torque_percent":100.*torque/full_scale,"fluid_torque_Nm":torque,
                "steady_s":self.steady,"rpm":self.rpm,"t_s":self.clock}

    def sample(self,dt,initial=False):
        self.cache.Clear()
        shaft=self.transform(MODEL+"/Shaft")
        head=self.transform(MODEL+"/Carriage")
        stand=self.transform(MODEL+"/Stand")
        rotor=self.transform(MODEL+"/Rotor")
        key_p=position(self.transform(MODEL+"/MotorKey"))
        sleeve=position(self.transform(MODEL+"/Sleeve"))
        shaft_p=position(shaft)
        rotor_p=position(rotor)
        key_local=position(self.transform(MODEL+"/MotorKey")*head.GetInverse())
        key_depth=float(np.dot(KEY_OFFSET-key_local,NORMAL))
        rotor_tip=np.asarray(rotor.Transform(Gf.Vec3d(0,0,ROTOR_TIP_LOCAL)),dtype=float)
        mark=np.asarray(rotor.Transform(Gf.Vec3d(0,0,ROTOR_MARK_LOCAL)),dtype=float)
        twist=shaft.ExtractRotationQuat()
        d=twist*self.last_quat.GetInverse()
        if not initial:
            angular=2*math.atan2(d.GetImaginary()[2],d.GetReal())
            angular=(angular+math.pi)%(2*math.pi)-math.pi
            obs=angular*60/(math.tau*dt)
            self.rpm+=min(1,dt/.12)*(obs-self.rpm)
        self.last_quat=twist
        wheel=self.transform(MODEL+"/Knob").ExtractRotationQuat()
        d=wheel*self.last_wheel.GetInverse()
        angle=2*math.atan2(d.GetImaginary()[0],d.GetReal())
        self.wheel_angle+=(angle+math.pi)%(2*math.pi)-math.pi
        self.last_wheel=wheel

        rotation=rotor.ExtractRotationMatrix()
        tip_tilt=math.degrees(math.acos(np.clip(rotation[2][2],-1,1)))
        cups={}
        for name in LABELS:
            matrix=self.transform(cup_path(name))
            xyz=position(matrix)
            tilt=math.degrees(math.acos(np.clip(matrix.ExtractRotationMatrix()[2][2],-1,1)))
            self.max_tilt[name]=max(self.max_tilt[name],tilt)
            speed=float(np.linalg.norm(xyz-self.prev_cup_xyz[name])/dt)
            self.prev_cup_xyz[name]=xyz
            drift=float(np.linalg.norm(xyz-self.samples_initial[name]))
            self.max_drift[name]=max(self.max_drift[name],drift)
            surface_z=self.fluid.sample_surface_z(name,matrix,mark)
            cups[name]={"xyz_m":xyz.tolist(),"tilt_deg":tilt,"speed_m_s":speed,
                        "liquid_supported":self.fluid.buckets[name].liquid_supported,
                        "surface_z_m":surface_z,
                        "rim_z_m":float(xyz[2])+BEAKER_HEIGHT,
                        "rotor_axis_error_m":float(np.linalg.norm(mark[:2]-xyz[:2])),
                        "groove_above_surface_m":float(mark[2]-surface_z)}
        return {"sim_time_s":self.clock,"head_xyz_m":position(head).tolist(),
                "head_above_stand_m":float(position(head)[2]-position(stand)[2]),
                "stand_xyz_m":position(stand).tolist(),"knob_xyz_m":position(self.transform(MODEL+"/Knob")).tolist(),
                "wheel_angle_rad":self.wheel_angle,"key_center_xyz_m":key_p.tolist(),
                "key_depth_m":key_depth,"motor_on":self.motor,"rpm_measured":self.rpm,
                "power_connected":self.power_connected,
                "spindle_fluid_force_N":self.fluid.filtered[:3].tolist(),
                "spindle_fluid_torque_Nm":self.fluid.filtered[3:].tolist(),
                "viscous_torque_by_cup_Nm":dict(self.fluid.axial),
                "shaft_xyz_m":shaft_p.tolist(),"sleeve_xyz_m":sleeve.tolist(),
                "sleeve_lift_m":float(sleeve[2]-shaft_p[2]-.003),
                "shaft_rot_deg":float(twist.GetAngle()) if hasattr(twist,"GetAngle") else
                        math.degrees(2*math.atan2(twist.GetImaginary()[2],twist.GetReal())),
                "rotor_alignment_deg":abs(math.degrees(2*math.acos(np.clip(
                    abs((rotor.ExtractRotationQuat()*twist.GetInverse()).GetReal()),0,1)))),
                "rotor_xyz_m":rotor_p.tolist(),"rotor_tip_xyz_m":rotor_tip.tolist(),
                "rotor_mark_xyz_m":mark.tolist(),"rotor_tilt_deg":tip_tilt,
                "coupler":self.clamp_mode,"cups":cups,"contacts":dict(self.contacts.by_device),
                "contact_surfaces":dict(self.contacts.contacts_detail)}

    def immersed(self,s,name):
        c=s["cups"][name]
        return (c["liquid_supported"] and c["rotor_axis_error_m"]<self.cfg["center_tolerance_m"] and
                abs(c["groove_above_surface_m"])<self.cfg["immersion_tolerance_m"] and
                s["rotor_tip_xyz_m"][2]>c["xyz_m"][2]+.006 and c["tilt_deg"]<2 and s["rotor_tilt_deg"]<3)

    def coupler_step(self,s):
        if self.motor:
            return
        lift=s["sleeve_lift_m"]
        b=np.array(s["rotor_xyz_m"])
        shaft_pose=self.transform(MODEL+"/Shaft")
        diff=np.asarray(shaft_pose.GetInverse().Transform(Gf.Vec3d(*b)),dtype=float)
        height=ROTOR_TOP-COUPLER_SEAM
        if self.clamp_mode=="closed" and lift>.0108:
            self.rotor_catch.Set(False)
            self.slide.Set(True)
            self.clamp_mode="guided"
            self.event("sleeve_open",lift_m=lift)
        elif self.clamp_mode=="guided":
            if diff[1]<-.0068 and self.contacts.on(MODEL+"/Rotor"):
                self.slide.Set(False)
                self.clamp_mode="detached"
                self.event("spindle_removed",travel_m=float(diff[1]))
            elif lift<.003 and abs(diff[1])<.001:
                self.slide.Set(False)
                self.rotor_catch.Set(True)
                self.clamp_mode="closed"
                self.event("spindle_locked")
        elif self.clamp_mode=="detached" and lift>.008 and abs(diff[0])<.0016 and \
                -.0016<diff[1]<.0010 and abs(diff[2]-height)<.0015 and s["rotor_alignment_deg"]<8.0:
            self.slide.Set(True)
            self.clamp_mode="guided"
            self.event("spindle_seated")

    def step(self,dt):
        self.clock+=dt
        self.cache.Clear()
        self.fluid.step(self.transform)
        s=self.sample(dt)
        # Passive over-centre retention in the added grip ring. Equal and
        # opposite local axial forces seat the sleeve at either travel stop.
        signed=(s["sleeve_lift_m"]-.5*SLEEVE_TRAVEL)*SLEEVE_DETENT_RATE_N_M
        f=max(-SLEEVE_DETENT_LIMIT_N,min(SLEEVE_DETENT_LIMIT_N,signed))
        self.detent_forces[0].Set(Gf.Vec3f(0,0,f))
        self.detent_forces[1].Set(Gf.Vec3f(0,0,-f))
        self.peak_key_travel=max(self.peak_key_travel,s["key_depth_m"])
        self.coupler_step(s)
        a=self.immersed(s,"A")
        b=self.immersed(s,"B")
        plate="A" if a else ("B" if b else None)
        if self.motor_key_pressed(s["key_depth_m"], dt):
            self.motor=not self.motor
            self.motor_drive.GetTargetVelocityAttr().Set(self.rpm_nominal*6 if self.motor else 0.0)
            if self.motor:
                self.steady=0.0
                self.torque_samples.clear()
                self.active_plate=plate
                self.set_display((plate or "A")+"Running")
                self.event("motor_on",sample=plate,press_m=s["key_depth_m"])
            else:
                sample = self.active_plate
                self.event("motor_off", sample=sample, steady_s=self.steady, press_m=s["key_depth_m"])
                # Save the stable window accumulated before the stop press.
                if sample and self.torque_samples and self.steady >= self.cfg["steady_duration_s"]:
                    self.readings[sample] = self.torque_reading()
                    self.event("measurement_recorded", sample=sample, **self.readings[sample])
                    self.set_display(sample+"Hold", self.readings[sample])
                else:
                    self.set_display((sample or "A")+"Stopped")
                self.active_plate=None
        if self.motor:
            if plate!=self.active_plate:
                self.active_plate=plate
                self.steady=0.
                self.torque_samples.clear()
                self.set_display((plate or "A")+"Running")
            usable=(plate and self.clamp_mode=="closed" and
                    abs(abs(self.rpm)-self.rpm_nominal)<self.cfg["settled_speed_error_rpm"] and
                    s["cups"][plate]["speed_m_s"]<.003)
            if usable:
                if self.fluid.tick%self.fluid.stride==0:
                    self.torque_samples.append(-math.copysign(1.,self.rpm)*self.fluid.axial[plate])
                self.steady+=dt
            else:
                self.steady=0.
                self.torque_samples.clear()
            if self.steady>=self.cfg["steady_duration_s"] and self.torque_samples:
                self.set_display(plate+"Stable",self.torque_reading())
            else:
                self.set_display((plate or "A")+"Running")
        s["motor_on"]=self.motor
        self.rinse_step(s,dt)
        s.update({"steady_s":self.steady,"wash_s":self.wash,"wash_travel_m":self.wash_travel,
                  "drain_s":self.drain,"coupler":self.clamp_mode,"display":self.screen})
        self.last=s
        return s

    def rinse_step(self,s,dt):
        if self.clamp_mode!="detached" or self.motor:
            self.previous_wash_point=None
            return
        rinse=s["cups"]["Rinse"]
        if not self.wash_completed:
            immersed=(rinse["liquid_supported"] and rinse["rotor_axis_error_m"]<.026 and s["rotor_tilt_deg"]<5 and
                      -.018<rinse["groove_above_surface_m"]<.009 and
                      s["rotor_tip_xyz_m"][2]>rinse["xyz_m"][2]+.010)
            if not immersed:
                self.previous_wash_point=None
                self.wash=0.
                self.wash_travel=0.
                return
            point=np.array(s["rotor_tip_xyz_m"][:2])-rinse["xyz_m"][:2]
            if self.previous_wash_point is not None:
                self.wash_travel+=float(np.linalg.norm(point-self.previous_wash_point))
            self.previous_wash_point=point
            self.wash+=dt
            if self.wash>=self.cfg["wash_duration_s"] and self.wash_travel>=self.cfg["wash_stir_travel_m"]:
                self.wash_completed=True
                self.event("spindle_stirred_in_rinse",duration_s=self.wash,travel_m=self.wash_travel)
        elif self.drain<self.cfg["drain_duration_s"]:
            above=(rinse["rotor_axis_error_m"]<.025 and
                   s["rotor_tip_xyz_m"][2]>rinse["rim_z_m"]+.003 and s["rotor_tilt_deg"]<6)
            self.drain=self.drain+dt if above else 0.
            if self.drain>=self.cfg["drain_duration_s"]:
                self.event("spindle_drained",duration_s=self.drain)

    def update_visible_liquid(self):
        if self.visual:
            self.fluid.visible()
            self.cable_anchor=update_power_visual(self.stage,self.power,self.cable_anchor)
