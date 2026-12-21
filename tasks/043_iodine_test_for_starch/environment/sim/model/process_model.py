"""Contact-driven metered liquid transport and conservative local iodine/starch reaction transport.

Only measured Barrel/Plunger and Body/Button relative motion emits material.
Rigid props remain under PhysX; this model never writes a prop pose or joint.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from . import liquid_visuals as visual
from .liquid_visuals import create_visuals
from .reaction_transport import CylindricalTransport
CUPS=visual.CUPS
TOOLS=visual.TOOLS
SAMPLES={"starch_sampler":"starch","water_sampler":"water"}

def rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q,dtype=float),-1))

class ProcessModel:
    # At 25C water has gamma~0.072N/m (IAPWS); 1% starch uses the same
    # first-order estimate. A conservative 0.5*Tate capillary force scale
    # retains a finite pendant volume at the 027 2mm-bore outlet.
    # This is an uncalibrated reduced nozzle model, not a hardware specification.
    SURFACE_TENSION_N_M=.072
    SAMPLER_OUTLET_RADIUS_M=.001
    TIP_FORCE_CORRECTION=.5
    def __init__(self,runtime):
        self.r=runtime;self.meta=runtime.meta;self.x=self.meta["experiment"]
        self.initial={n:float(self.x["sample_volume_ml"] if n in SAMPLES else self.x["iodine_reservoir_ml"]) for n in TOOLS}
        self.remaining=dict(self.initial);self.emitted={n:0. for n in TOOLS};self.delivered={n:0. for n in TOOLS}
        self.full={n:0 for n in TOOLS};self.cycles={n:0 for n in TOOLS}
        self.maximum={n:0. for n in TOOLS};self.armed=True
        self.cups={n:{"starch":0.,"water":0.,"iodine":0.} for n in CUPS}
        self.flight=[];self.spilled=0.;self.spilled_iodine_ml=0.;self.events=[];self.press_events=[];self.last_jet={n:None for n in SAMPLES}
        self.impact={n:[] for n in CUPS};self.mixed={n:0. for n in CUPS}
        self.acceleration={n:np.zeros(3) for n in CUPS};self.previous_velocity={}
        self.normal={n:np.array([0.,0.,1.]) for n in CUPS}
        self.tool_geometry={};self.objects=self.r.object_states();self.actuators=self.r.actuator_states()
        self.rest={n:self._relative_q(n) for n in TOOLS}
        self.reaction={n:CylindricalTransport(self.meta["objects"][n]["inner_radius_m"]-.00003,
            self.meta["objects"][n]["inner_floor_local_m"],self.x.get("reaction_transport",{})) for n in CUPS}
        self.update(0.)

    @property
    def time_s(self):return self.r.steps/240.

    def _relative_q(self,name):
        body=self.objects[name];act=self.actuators[name]
        return float(rotation(body["quaternion_wxyz"]).inv().apply(np.asarray(act["position_m"])-body["position_m"])[2])

    def level(self,name):
        info=self.meta["objects"][name];volume=sum(self.cups[name].values())
        # 14.47mm visual radius leaves a 30um glass separation and reproduces
        # the final cup's measured 5mL surface (9.8047mm) within 0.01mm.
        radius=info["inner_radius_m"]-.00003
        return info["inner_floor_local_m"]+volume*1e-6/(math.pi*radius**2)

    def _pending_tip(self,name):
        return max(0.,self.initial[name]*self.maximum[name]-self.emitted[name]) if name in SAMPLES else 0.

    def _emit(self,name,volume_ml,speed_mps=None,is_jet=False):
        volume_ml=min(max(0.,float(volume_ml)),self.remaining[name])
        if volume_ml<1e-9:return
        g=self.tool_geometry[name];body=self.objects[name]
        velocity=np.asarray(body["linear_velocity_mps"])+np.cross(np.asarray(body["angular_velocity_radps"]),np.asarray(g["nozzle_world_m"])-body["position_m"])
        if speed_mps is not None:speed=float(speed_mps)
        elif name in SAMPLES:speed=np.clip(volume_ml*1e-6/max(self.dt,1e-6)/(math.pi*.001**2),.03,2.)
        else:speed=.015
        velocity=velocity+np.asarray(g["direction_world"])*speed
        self.flight.append({"source":name,"volume_ml":volume_ml,"position":np.array(g["nozzle_world_m"]),"velocity":velocity,"age":0.,"is_jet":bool(is_jet)})
        if is_jet:self.last_jet[name]={"time_s":self.time_s,"velocity":velocity.copy()}
        self.remaining[name]-=volume_ml;self.emitted[name]+=volume_ml
        if self.emitted[name]-volume_ml<1e-8:
            self.events.append({"event":"first_emission","source":name,"time_s":self.time_s})

    def update(self,dt):
        self.dt=float(dt);self.objects=self.r.object_states();self.actuators=self.r.actuator_states()
        for name in TOOLS:
            info=self.meta["objects"][name];body=self.objects[name];r=rotation(body["quaternion_wxyz"])
            q=self._relative_q(name);stroke=max(0.,self.rest[name]-q);fraction=np.clip(stroke/info["stroke_m"],0.,1.)
            nozzle=np.asarray(body["position_m"])+r.apply(info["nozzle_local_m"])
            self.tool_geometry[name]={"actuator_q_m":q,"stroke_m":stroke,"stroke_fraction":float(fraction),
                "nozzle_world_m":nozzle.tolist(),"direction_world":r.apply(info["nozzle_direction_local"]).tolist()}
            if dt<=0:continue
            if name in SAMPLES:
                delta=max(0.,fraction-self.maximum[name])
                self.maximum[name]=max(self.maximum[name],float(fraction))
                pending=self._pending_tip(name)
                radius=self.SAMPLER_OUTLET_RADIUS_M
                capillary_ml=self.TIP_FORCE_CORRECTION*2*math.pi*radius*self.SURFACE_TENSION_N_M/(1000*9.81)*1e6
                speed=delta*self.initial[name]*1e-6/(dt*math.pi*radius**2)
                weber=1000*speed**2*(2*radius)/self.SURFACE_TENSION_N_M
                # Tiny seal/readback motion first changes a bound meniscus.
                # Only physical capillary detachment or a sustained-flow jet
                # produces airborne material. No controller/contact gate is used.
                if pending>=capillary_ml or weber>=1.:
                    self._emit(name,pending,speed_mps=speed if weber>=1. else .015,is_jet=weber>=1.)
                if fraction>=.97:self.full[name]=1
            elif self.armed and fraction>=.97:
                self.full[name]+=1;self.armed=False
                self._emit(name,float(self.x["drop_volume_ml"]))
                evidence={"event":"full_press","time_s":self.time_s,"source":name,**self.tool_geometry[name]}
                evidence["cup_clearances_m"]={}
                for cup in CUPS:
                    obj=self.objects[cup];local=rotation(obj["quaternion_wxyz"]).inv().apply(nozzle-obj["position_m"])
                    evidence["cup_clearances_m"][cup]={"horizontal_offset_m":float(np.linalg.norm(local[:2])),"above_liquid_m":float(local[2]-self.level(cup))}
                self.press_events.append(evidence)
            elif not self.armed and fraction<=.08:
                self.cycles[name]+=1;self.armed=True
                self.press_events.append({"event":"reset","time_s":self.time_s,"source":name,"actuator_q_m":q})
        if dt>0:self._transport(dt)
        for cup in CUPS:
            obj=self.objects[cup];r=rotation(obj["quaternion_wxyz"]);v=np.asarray(obj["linear_velocity_mps"])
            if dt>0:
                old=self.previous_velocity.get(cup,v)
                a=np.clip((v-old)/dt,-2.,2.)
                self.acceleration[cup]+=(a-self.acceleration[cup])*(1-math.exp(-dt/.08))
                target=r.inv().apply(np.array([0.,0.,1.])+self.acceleration[cup]/9.81)
                self.normal[cup]+=(target-self.normal[cup])*(1-math.exp(-dt/.06))
                self.normal[cup]/=np.linalg.norm(self.normal[cup])
                volume=sum(self.cups[cup].values())
                self.reaction[cup].advance(dt,self.time_s,volume,self.cups[cup]["starch"]/max(volume,1.e-20),
                    r.inv().apply(self.acceleration[cup]),r.inv().apply(obj["angular_velocity_radps"]))
                self.mixed[cup]=self.reaction[cup].statistics()["mixing_fraction"]
            self.previous_velocity[cup]=v.copy()
        self._masses()


    def _transport(self,dt):
        keep=[]
        table=float(self.meta["task_frame_translation_m"][2])
        for packet in self.flight:
            before=packet["position"].copy()
            packet["velocity"][2]-=9.81*dt
            packet["position"]+=packet["velocity"]*dt;packet["age"]+=dt
            captured=False
            for cup in CUPS:
                info=self.meta["objects"][cup];obj=self.objects[cup]
                r=rotation(obj["quaternion_wxyz"]);p=np.asarray(obj["position_m"])
                local=r.inv().apply(packet["position"]-p);old=r.inv().apply(before-p)
                inside=np.linalg.norm(local[:2])<info["inner_radius_m"]-.00010
                level=self.level(cup)
                if inside and local[2]<=level and old[2]>=level-.001:
                    kind=SAMPLES.get(packet["source"],"iodine")
                    amount=packet["volume_ml"];self.cups[cup][kind]+=amount
                    self.delivered[packet["source"]]+=amount;captured=True
                    # The same geometric capture remains authoritative. Interpolate only
                    # its recorded landing location, not the volume/capture criterion.
                    alpha=float(np.clip((old[2]-level)/max(old[2]-local[2],1.e-20),0.,1.))
                    landing=old+alpha*(local-old)
                    event={"time_s":self.time_s,"xy":landing[:2].tolist(),"xyz":landing.tolist(),
                        "volume_ml":amount,"kind":kind}
                    self.impact[cup].append(event)
                    self.impact[cup]=self.impact[cup][-64:]
                    if kind=="iodine":
                        self.reaction[cup].set_volume(sum(self.cups[cup].values()))
                        self.reaction[cup].seed(landing,amount,self.x["iodine_concentration_mol_l"],self.time_s)
                        self.events.append({"event":"iodine_landed","cup":cup,"time_s":self.time_s,"volume_ml":amount})
                    break
            if captured:continue
            if packet["position"][2]<=table+.0001 or packet["age"]>3.:
                self.spilled+=packet["volume_ml"]
                if packet["source"]=="iodine":self.spilled_iodine_ml+=packet["volume_ml"]
            else:keep.append(packet)
        self.flight=keep

    def _masses(self):
        for name in TOOLS:
            info=self.meta["objects"][name]
            bottom=info["liquid_cavity_bottom_z_m"];top=info["liquid_cavity_top_z_m"]
            barrel_remaining=self.initial[name]*(1-self.maximum[name]) if name in SAMPLES else self.remaining[name]
            fraction=barrel_remaining/max(self.initial[name],1e-10)
            center=np.array([0.,0.,bottom+(top-bottom)*fraction*.5])
            if name in SAMPLES and self.remaining[name]>1e-10:
                center=(center*barrel_remaining+np.asarray(info["nozzle_local_m"])*self._pending_tip(name))/self.remaining[name]
            self.r.update_contents_mass(name,self.remaining[name],center)
        for cup in CUPS:
            info=self.meta["objects"][cup];floor=info["inner_floor_local_m"]
            self.r.update_contents_mass(cup,sum(self.cups[cup].values()),[0.,0.,(floor+self.level(cup))*.5])

    def state(self):
        tools={n:{**self.tool_geometry[n],"remaining_ml":self.remaining[n],"source_emitted_ml":self.emitted[n],
            "delivered_ml":self.delivered[n],"pending_tip_ml":self._pending_tip(n),
            "barrel_remaining_ml":self.initial[n]*(1-self.maximum[n]) if n in SAMPLES else self.remaining[n],"full_presses":self.full[n],"completed_cycles":self.cycles[n]} for n in TOOLS}
        cups={}
        for cup in CUPS:
            info=self.meta["objects"][cup];obj=self.objects[cup];r=rotation(obj["quaternion_wxyz"]);p=np.asarray(obj["position_m"])
            level=self.level(cup)
            cups[cup]={"sample_ml":self.cups[cup]["starch"]+self.cups[cup]["water"],"iodine_ml":self.cups[cup]["iodine"],
                "sample_by_source_ml":{n:self.cups[cup][n] for n in ["starch","water"]},
                "total_ml":sum(self.cups[cup].values()),"liquid_surface_world_m":(p+r.apply([0,0,level])).tolist(),
                "liquid_center_local_z_m":level,"opening_world_m":(p+r.apply(info["opening_local_m"])).tolist(),
                "opening_radius_m":info["inner_radius_m"],"spilled_ml":0.,"mixing_fraction":self.mixed[cup],
                "reaction_transport":self.reaction[cup].statistics(),
                "colour_observation":"empty" if sum(self.cups[cup].values())<1e-6 else "blue" if self.reaction[cup].statistics()["complexed_iodine_equivalent_mol"]>1.e-9 else "pale yellow-brown" if self.cups[cup]["iodine"]>.001 else "hazy starch" if self.cups[cup]["starch"]>1.e-6 else "colourless"}
        airborne=sum(p["volume_ml"] for p in self.flight);initial=sum(self.initial.values())
        accounted=sum(self.remaining.values())+airborne+self.spilled+sum(c["total_ml"] for c in cups.values())
        stock_mol_ml=float(self.x["iodine_concentration_mol_l"])*.001
        iodine_cups=sum(self.reaction[c].statistics()["iodine_equivalent_mol"] for c in CUPS)
        iodine_other=stock_mol_ml*(self.remaining["iodine"]+self.spilled_iodine_ml+
            sum(p["volume_ml"] for p in self.flight if p["source"]=="iodine"))
        iodine_initial=stock_mol_ml*self.initial["iodine"]
        return {"tools":tools,"cups":cups,"material":{"initial_ml":initial,"accounted_ml":accounted,
            "in_flight_ml":airborne,"spilled_ml":self.spilled,"volume_error_ml":accounted-initial,
            "iodine_equivalent_initial_mol":iodine_initial,"iodine_equivalent_in_cups_mol":iodine_cups,
            "iodine_equivalent_source_flight_spill_mol":iodine_other,
            "iodine_equivalent_error_mol":iodine_cups+iodine_other-iodine_initial}}

    def sync_visuals(self):
        stage=self.r.stage;vi=self.meta["liquid_visuals"];now=self.time_s
        for cup in CUPS:
            info=self.meta["objects"][cup];obj=self.objects[cup];r=rotation(obj["quaternion_wxyz"]);p=np.asarray(obj["position_m"])
            volume=sum(self.cups[cup].values())
            starch=self.cups[cup]["starch"]/max(volume,1.e-20)
            initial=np.array([.985,.995,1.])*(1-starch)+np.array([.965,.98,.96])*starch
            visual.update_liquid(stage,vi["cups"][cup]["mesh"],p,r,volume,info["inner_radius_m"]-.00003,
                info["inner_floor_local_m"],self.normal[cup],self.impact[cup],now)
            visual.update_concentration(stage,vi["cups"][cup],self.reaction[cup],p,r,initial)
        for name in TOOLS:
            info=self.meta["objects"][name];obj=self.objects[name];r=rotation(obj["quaternion_wxyz"]);p=np.asarray(obj["position_m"])
            radius=float(info["liquid_cavity_radius_m"]);render_radius=radius-.00002
            barrel_remaining=self.initial[name]*(1-self.maximum[name]) if name in SAMPLES else self.remaining[name]
            displayed=barrel_remaining
            if name in SAMPLES:
                # A microscopic optical separation from PP, with a flat piston
                # interface. Accounted volume remains the nominal bore volume.
                polygon=96*math.sin(2*math.pi/96)/(2*math.pi)
                displayed*=((render_radius/radius)**2)*polygon
            visual.update_liquid(stage,vi["sources"][name]["mesh"],p,r,displayed,
                render_radius,info["liquid_cavity_bottom_z_m"],meniscus_m=0. if name in SAMPLES else .00038)
            flying=[f for f in self.flight if f["source"]==name]
            lines=[]
            jet=self.last_jet.get(name)
            if jet is not None and now-jet["time_s"]<=.025:
                nozzle=np.array(self.tool_geometry[name]["nozzle_world_m"])
                for cup in CUPS:
                    obj=self.objects[cup];cr=rotation(obj["quaternion_wxyz"]);cp=np.asarray(obj["position_m"])
                    local=cr.inv().apply(nozzle-cp);dz=local[2]-self.level(cup)
                    if np.linalg.norm(local[:2])<self.meta["objects"][cup]["inner_radius_m"] and dz>0:
                        v=jet["velocity"];vz=float(v[2])
                        flight=(vz+math.sqrt(max(0.,vz*vz+2*9.81*dz)))/9.81
                        ts=np.linspace(0,max(.0001,flight),16)
                        line=nozzle+ts[:,None]*v
                        line[:,2]-=.5*9.81*ts**2
                        lines.append(line);break
            visual.update_curves(stage,vi["streams"][name],lines,.0018)
            if name in SAMPLES:
                drops=[f for f in flying if not f["is_jet"]]
                positions=[f["position"] for f in drops];volumes=[f["volume_ml"] for f in drops];velocities=[f["velocity"] for f in drops]
                pendant=self._pending_tip(name)
                if pendant>1e-8:
                    drop_radius=(pendant*1e-6*3/(4*math.pi))**(1/3)
                    positions.append(np.asarray(self.tool_geometry[name]["nozzle_world_m"])+np.asarray(self.tool_geometry[name]["direction_world"])*drop_radius*.6)
                    volumes.append(pendant);velocities.append(np.zeros(3))
                visual.update_drops(stage,vi["pendants"][name],positions,volumes,np.asarray(velocities).reshape(-1,3))
        drops=[f for f in self.flight if f["source"]=="iodine"]
        visual.update_drops(stage,vi["drops"],[f["position"] for f in drops],[f["volume_ml"] for f in drops],
            np.asarray([f["velocity"] for f in drops]).reshape(-1,3))

