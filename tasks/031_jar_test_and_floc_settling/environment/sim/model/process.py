"""JLT timer and reduced-order suspension driven by sampled PhysX measurements."""
from collections import deque
from heapq import heappop, heappush
from math import ceil, exp, pi

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from .apparatus import FLOOR, JAR_FLOOR, JAR_RADIUS, JAR_RIM, MIXER, NORMAL
from .liquid import Liquid, TALL_BOTTOM, arrays as usda_array, wave_height
from .scene import JARS, dose_sources
from .usd_tools import material

SEGMENTS = ("abcdef","bc","abged","abgcd","fgbc","afgcd","afgecd","abc","abcdefg","abfgcd")
CONTROLS = ("Set","SpeedDown","SpeedUp","LampSwitch")
SPEED_KEYS = {"SpeedDown":-1,"SpeedUp":1}
SPOUT = np.array([-.020,0,.0495])
CUP_BORE = .0155
CUP_FLOOR = .0025
CUP_RIM = .049
CUP_A = pi*CUP_BORE**2
rng = np.random.default_rng(71)
rad = np.sqrt(rng.random(480))*.045
a = rng.random(480)*2*pi
SAMPLE_XY = np.c_[rad*np.cos(a),rad*np.sin(a)]
SAMPLE_Z = rng.random(480)
FLOCS = rng.uniform(.00062,.0019,480)
FLOC_APPEARANCE = rng.permutation(np.linspace(0.,.93,len(FLOCS)))
FLOC_MOBILITY = .42+.82*(FLOCS-FLOCS.min())/(FLOCS.max()-FLOCS.min())
CUP_SAMPLES = SAMPLE_XY*(CUP_BORE/.045)
KAOLIN=(.89,.855,.79)
SUSPENSION_DEPTH_M=.042
KAOLIN_EXTINCTION_M=np.array([6.4,6.8,7.4])
FLOC_EXTINCTION_M=np.array([.65,4.6,11.8])
KAOLIN_SCATTER=np.array([.94,.93,.91])
FLOC_SCATTER_LOSS=np.array([.0,.055,.135])
BACKLIGHT_RAMP_S=.65


def smoothstep(value):
    value=np.clip(value,0.,1.)
    return value*value*(3.-2.*value)

def dose_capacity(normal):
    if normal[2]<=.024:
        return 0.
    top=np.clip(((normal@SPOUT)-CUP_SAMPLES@normal[:2])/normal[2],CUP_FLOOR,CUP_RIM)
    return float(np.mean(top-CUP_FLOOR)*CUP_A*1e6)


def suspension_material(stage,path):
    mat=material(stage,path,KAOLIN,.010,1.333)
    shader=UsdShade.Shader.Get(stage,path+"/MDL")
    shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"),"mdl")
    shader.SetSourceAssetSubIdentifier("OmniSurface","mdl")
    # Kaolin scatters within the liquid. The air–water boundary stays smooth.
    for name,kind,value in (
        ("diffuse_reflection_weight",Sdf.ValueTypeNames.Float,0.),
        ("specular_reflection_weight",Sdf.ValueTypeNames.Float,1.),
        ("specular_reflection_ior",Sdf.ValueTypeNames.Float,1.333),
        ("specular_reflection_roughness",Sdf.ValueTypeNames.Float,.010),
        ("enable_specular_transmission",Sdf.ValueTypeNames.Bool,True),
        ("specular_transmission_weight",Sdf.ValueTypeNames.Float,1.),
        ("specular_transmission_color",Sdf.ValueTypeNames.Color3f,Gf.Vec3f(1.)),
        ("specular_transmission_scattering_depth",Sdf.ValueTypeNames.Float,SUSPENSION_DEPTH_M),
        ("specular_transmission_scattering_color",Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*KAOLIN_SCATTER)),
        ("specular_transmission_scatter_anisotropy",Sdf.ValueTypeNames.Float,.14),
        ("coat_weight",Sdf.ValueTypeNames.Float,0.),
        ("subsurface_weight",Sdf.ValueTypeNames.Float,0.),
        ("emission_weight",Sdf.ValueTypeNames.Float,0.),
    ):
        shader.CreateInput(name,kind).Set(value)
    for name in ("glass_color","reflection_color","glass_ior","frosting_roughness","depth"):
        shader.GetPrim().RemoveProperty(f"inputs:{name}")
    mat.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(),"out")
    return mat,shader


class Process:
    def __init__(self, stage, cfg, *, relative_error_tolerance):
        self.s=stage
        self.cfg=cfg["process"]
        self.relative_error_tolerance = relative_error_tolerance
        self.iteration=0
        self.t=0.
        self.started=None
        self.stopped=None
        self.lamp=False
        self.lamp_started=None
        self.setpoint=self.cfg["rapid_rpm"]
        self.dose_paths=dose_sources(self.cfg)
        self.initial_volume=np.array([stage.GetPrimAtPath(jar).GetAttribute("beaker:initialVolumeMl").Get()
                                      for jar in JARS],dtype=float)
        self.preloaded=self.initial_volume-self.cfg["initial_sample_ml"]
        self.dose=np.zeros(2)
        self.dose[:len(self.dose_paths)]=self.cfg["dose_ml"]
        self.added=np.zeros(2)
        self.rpm=np.zeros(2)
        self.spilled=np.zeros(2)
        self.flow=np.zeros(2)
        self.flow_segments=[None,None]
        self.flow_widths=[None,None]
        self.arrivals=[[],[]]
        self.ripples=[deque(),deque()]
        self.in_transit=np.zeros(2)
        self.wall_dose=np.zeros(2)
        self.experimental_seconds=np.zeros(2)
        self.continuous_speed_seconds=np.zeros(2)
        self.floc_spin=np.zeros(2)
        self.settling_seconds=0.
        self.quiet_settling_s=None
        self.parked=np.zeros(2,dtype=bool)
        self.previous_shaft_heading=None
        self.held_speed_keys={k:0. for k in SPEED_KEYS}
        self.previous_buttons={n:False for n in CONTROLS}
        self.events=[]
        self.speed_repeat={k:0. for k in SPEED_KEYS}
        self.mixer_xyz=np.asarray(cfg["environment"]["workspace_origin_m"])+cfg["layout"]["mixer_position_m"]
        self.jar_seats=np.array([self.mixer_xyz+[(i-3.5)*.139,-.036,FLOOR] for i in cfg["layout"]["stations"]])
        self.jar_xyz=self.jar_seats.copy()
        self.jar_xyz[:,1]-=cfg["layout"]["sample_forward_offsets_m"]
        self.panel_pos={n:np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(
                          stage.GetPrimAtPath(f"{MIXER}/{n}")).ExtractTranslation()) for n in CONTROLS}
        self.motor=[UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{MIXER}/Spin_{i:02d}"),"angular")
                    for i in range(1,7)]
        self.loading_height=cfg["layout"].get("left_paddle_loading_height_m",0.)
        self.loading_rod_released=False
        self.loading_rod_capture=None
        self.loading_rod_seated=False
        self.lift=[UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"{MIXER}/Lift_{i:02d}"),"linear")
                   for i in cfg["layout"]["stations"]]
        self.last_rpm_command=None
        self.speed_change_requested=False
        self.led_state=None
        self.liquid_surfaces=[]
        self.optics=[]
        self.cup_liquid=[]
        self.flocs=[]
        self.bed=[]
        self.bed_color=[]
        self.stream=[]
        self.floc_material=material(stage,"/World/ProcessMaterials/Floc",(.52,.49,.42),.84)
        self.water=material(stage,"/World/ProcessMaterials/ClearWater",(1.,1.,1.),.025,1.333,0.)
        self.stream_water=material(stage,"/World/ProcessMaterials/ClearStream",(1.,1.,1.),.014,1.333,0.)
        for i,jar in enumerate(JARS):
            mat,shader=suspension_material(stage,jar+"/SuspensionOptics")
            self.optics.append(shader)
            self.liquid_surfaces.append(Liquid(stage,jar+"/Suspension",stage.GetPrimAtPath(jar),
                                                TALL_BOTTOM,JAR_RIM,mat))
            if i<len(self.dose_paths):
                cup=self.dose_paths[i]
                dose_bottom=((0.,CUP_FLOOR),(CUP_BORE,CUP_FLOOR))
                self.cup_liquid.append(Liquid(stage,cup+"/DoseLiquid",stage.GetPrimAtPath(cup),
                                              dose_bottom,CUP_RIM,self.water))
            spots=UsdGeom.Points.Define(stage,jar+"/Flocs")
            spots.CreatePointsAttr(usda_array(np.c_[SAMPLE_XY,np.full(len(SAMPLE_XY),JAR_FLOOR)]))
            spots.CreateWidthsAttr(np.full(len(SAMPLE_XY),.0005).tolist())
            UsdShade.MaterialBindingAPI.Apply(spots.GetPrim()).Bind(self.floc_material)
            self.flocs.append(spots)
            bed=UsdGeom.Cylinder.Define(stage,jar+"/SettledBed")
            bed.CreateRadiusAttr(JAR_RADIUS-.0007)
            bed.CreateHeightAttr(.001)
            if not bed.GetOrderedXformOps():
                bed.AddTranslateOp().Set(Gf.Vec3d(0,0,JAR_FLOOR+.0006))
            sediment=material(stage,jar+"/Sediment",(.43,.34,.24),.84)
            sediment_surface=UsdShade.Shader.Get(stage,jar+"/Sediment/Preview")
            self.bed_color.append(sediment_surface.GetInput("diffuseColor"))
            UsdShade.MaterialBindingAPI.Apply(bed.GetPrim()).Bind(sediment)
            self.bed.append(bed)
            stream=UsdGeom.BasisCurves.Define(stage,f"/World/DoseStream{i}")
            stream.CreateCurveVertexCountsAttr([9])
            stream.CreateTypeAttr("linear")
            stream.CreateWidthsAttr([.00125]*9)
            stream.SetWidthsInterpolation("vertex")
            stream.CreatePointsAttr(usda_array(np.zeros((9,3))))
            stream.CreateVisibilityAttr("invisible")
            UsdShade.MaterialBindingAPI.Apply(stream.GetPrim()).Bind(self.stream_water)
            self.stream.append(stream)
        self.led_on=material(stage,f"{MIXER}/EnabledDigits",(.53,.56,.54),.22)
        shader=UsdShade.Shader.Get(stage,f"{MIXER}/EnabledDigits/Preview")
        shader.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.40,.43,.41))
        self.led_off=material(stage,f"{MIXER}/DisabledDigits",(.008,.009,.009),.36)
        self.leds={}
        for r in range(2):
            for d in range(3):
                for a in "abcdefg":
                    root=stage.GetPrimAtPath(f"{MIXER}/LED_{r}_{d}_{a}")
                    mesh=next(p for p in root.GetChildren() if p.IsA(UsdGeom.Mesh))
                    self.leds[r,d,a]=UsdShade.MaterialBindingAPI.Apply(mesh)

    def step(self,dt,bodies,contacts):
        self.t+=dt
        self.iteration+=1
        for i,jar in enumerate(JARS):
            if jar in bodies:
                self.jar_xyz[i]=bodies[jar][0]
        self.dosing(dt,bodies)
        self.controls(dt,bodies,contacts)
        rpm=np.array([abs(bodies[f"{MIXER}/Station_{i:02d}"][2][2])*30/pi for i in (3,4)])
        if self.stopped is not None:
            headings=np.array([np.arctan2(rotation[1,0],rotation[0,0])
                               for rotation in (bodies[f"{MIXER}/Station_{i:02d}"][1] for i in (3,4))])
            if self.previous_shaft_heading is not None:
                # A latched shaft can retain a cached angular velocity even
                # when its measured orientation is stationary.
                rotation_step=(headings-self.previous_shaft_heading+pi)%(2*pi)-pi
                rpm=np.where(self.parked,np.abs(rotation_step)*30/(pi*dt),rpm)
            self.previous_shaft_heading=headings
        limits=self.cfg
        if self.started is not None:
            rapid = np.all(abs(rpm - limits["rapid_rpm"])
                           <= limits["rapid_rpm"] * self.relative_error_tolerance + 1e-12)
            if limits.get("accelerated_timing",False) and self.speed_change_requested:
                rapid=False
            slow = np.all(abs(rpm - limits["slow_rpm"])
                          <= limits["slow_rpm"] * self.relative_error_tolerance + 1e-12)
            qualified=np.array([rapid,slow])
            self.continuous_speed_seconds=np.where(qualified,self.continuous_speed_seconds+dt,0.)
            self.experimental_seconds=np.maximum(self.experimental_seconds,self.continuous_speed_seconds)
        elapsed=0. if self.started is None else self.t-self.started
        if limits.get("accelerated_timing",False):
            timer_finished=self.experimental_seconds[1]>=limits["slow_s"]-1e-8
        else:
            timer_finished=elapsed>=60*limits["timer_min"]
        command=self.setpoint if self.started is not None and not timer_finished else 0.
        if command!=self.last_rpm_command:
            for d in self.motor:
                d.GetTargetVelocityAttr().Set(float(6*command))
            self.last_rpm_command=command
        if command==0 and timer_finished and np.max(rpm)<limits["stopped_rpm_max"]:
            if self.stopped is None:
                self.stopped=self.t
                # The stopped drive resists accidental rotation during the
                # subsequent vertical pull on the self-locking shafts.
                for drive in self.motor:
                    drive.GetDampingAttr().Set(.075)
                for site in (3,4):
                    rotation=bodies[f"{MIXER}/Station_{site:02d}"][1]
                    angle=float(np.degrees(np.arctan2(rotation[1,0],rotation[0,0])))
                    drive=self.motor[site-1]
                    drive.GetTargetPositionAttr().Set(angle)
                    drive.GetStiffnessAttr().Set(.024)
                    drive.GetMaxForceAttr().Set(.22)
                self.events.append(["paddles_stopped",self.t])
        if self.stopped is not None:
            self.settling_seconds=self.t-self.stopped
            if self.quiet_settling_s is None and self.settling_seconds+1e-8>=limits["settling_s"]:
                self.quiet_settling_s=self.settling_seconds
        for i,site in enumerate((3,4)):
            path=f"{MIXER}/Station_{site:02d}"
            lift=bodies[path][0][2]-self.mixer_xyz[2]
            if i==0 and self.loading_height and not self.loading_rod_released and self.started is None:
                if lift<self.loading_height-.003 and contacts(path):
                    # Once unlocked, let the fingertips push a damped slider.
                    self.lift[0].GetStiffnessAttr().Set(0.)
                    self.lift[0].GetDampingAttr().Set(4.5)
                    self.lift[0].GetMaxForceAttr().Set(.7)
                    self.loading_rod_released=True
                    self.events.append(["left_loading_rod_unlatched",self.t])
            if i==0 and self.loading_rod_released and not self.loading_rod_seated:
                drive=self.lift[0]
                if self.loading_rod_capture is None and lift<.0105:
                    # The working-height detent takes up the final guide clearance.
                    self.loading_rod_capture=self.t,lift
                    drive.GetStiffnessAttr().Set(1100.)
                    drive.GetDampingAttr().Set(11.)
                    drive.GetMaxForceAttr().Set(1.35)
                if self.loading_rod_capture is not None:
                    capture_time,capture_height=self.loading_rod_capture
                    travel=smoothstep((self.t-capture_time)/.42)
                    drive.GetTargetPositionAttr().Set(float(capture_height*(1.-travel)))
                    if travel==1. and lift<.001:
                        self.loading_rod_seated=True
                        self.events.append(["left_loading_rod_seated",self.t])
            if lift>=limits["parked_min_m"] and self.stopped is not None and not self.parked[i] and contacts(path):
                self.lift[i].GetTargetPositionAttr().Set(.071)
                self.parked[i]=True
                self.events.append([f"lift_{site}",self.t])
        self.rpm=rpm
        self.floc_spin=(self.floc_spin+np.minimum(.65,rpm*pi/130)*dt)%(2*pi)

    def controls(self,dt,bodies,contacts):
        norm=np.asarray(NORMAL)
        for name in CONTROLS:
            path=f"{MIXER}/{name}"
            p,r,_=bodies[path]
            if name=="LampSwitch":
                actuated=r[2,1]<-.120
            else:
                actuated=(p-self.panel_pos[name])@norm>.00165
            if not self.previous_buttons[name] and actuated and contacts(path):
                self.events.append([name,self.t])
                if name=="Set" and self.started is None:
                    self.started=self.t
                if name in SPEED_KEYS and self.started is not None:
                    self.speed_change_requested=True
                    self.speed_repeat[name]=0.
                    self.setpoint=int(np.clip(self.setpoint+SPEED_KEYS[name],10,300))
                if name=="LampSwitch":
                    self.lamp=True
                    self.lamp_started=self.t
                    joint=self.s.GetPrimAtPath(path+"Joint")
                    UsdPhysics.DriveAPI.Get(joint,"angular").GetTargetPositionAttr().Set(-12.)
            if name in SPEED_KEYS:
                if actuated and self.started is not None:
                    self.held_speed_keys[name]+=dt
                    if self.held_speed_keys[name]>.35:
                        self.speed_repeat[name]+=dt*self.cfg["stirrer_setpoint_repeat_rpm_s"]
                        increments=int(self.speed_repeat[name])
                        self.setpoint=int(np.clip(self.setpoint+SPEED_KEYS[name]*increments,10,300))
                        self.speed_repeat[name]-=increments
                else:
                    self.held_speed_keys[name]=0.
            self.previous_buttons[name]=actuated

    def dosing(self,dt,bodies):
        for i,path in enumerate(self.dose_paths):
            packets=self.ripples[i]
            while packets and self.t-packets[0][0]>=2.2:
                packets.popleft()
            self.flow_segments[i]=None
            self.flow_widths[i]=None
            self.flow[i]=0.
            if self.dose[i]<=0 and not self.arrivals[i]:
                continue
            p,rot,_=bodies[path]
            spout=p+rot@SPOUT
            n=rot[2]
            downward=np.clip((.83-n[2])/.83,0,1)
            retained=dose_capacity(n)
            flow=min(self.dose[i],max(0.,self.dose[i]-retained),dt*7.5*downward)
            self.flow[i]=flow/dt
            self.dose[i]-=flow
            if flow:
                center=self.jar_xyz[i]
                rim_z=center[2]+JAR_RIM
                velocity=-.12*rot[:2,0]

                def fall_time(z):
                    return np.sqrt(2*max(0.,spout[2]-z)/9.81)

                rim_xy=spout[:2]+velocity*fall_time(rim_z)-center[:2]
                radius=np.linalg.norm(rim_xy)
                crosses_mouth = spout[2] > rim_z + .001 and radius < JAR_RADIUS - .0012
                starts_inside = False
                if not crosses_mouth:
                    jar = bodies.get(JARS[i])
                    local = spout - center if jar is None else jar[1].T @ (spout - center)
                    bottom_radii, bottom_heights = zip(*TALL_BOTTOM[1:])
                    inner_radius = np.interp(local[2], bottom_heights, bottom_radii)
                    # The liquid model assumes a settled, nearly upright receiver.
                    starts_inside = (
                        (jar is None or jar[1][2, 2] > .996)
                        and JAR_FLOOR < local[2] <= JAR_RIM
                        and np.linalg.norm(local[:2]) < inner_radius - .0012
                    )
                if crosses_mouth or starts_inside:
                    surface=self.liquid_surfaces[i]
                    _,upper=surface.shape(self.initial_volume[i]+self.added[i])
                    air_time=fall_time(center[2]+upper[0])
                    travel=np.linspace(0,air_time,9)
                    xy=spout[:2]+travel[:,None]*velocity-center[:2]
                    radial=np.linalg.norm(xy,axis=1)
                    # At the wall the stream continues downward as a film.
                    xy*=np.minimum(1.,(JAR_RADIUS-.00065)/np.maximum(radial,1e-9))[:,None]
                    trajectory=np.c_[xy+center[:2],spout[2]-4.905*travel**2]
                    if air_time > 0:
                        self.flow_segments[i]=trajectory
                        speed=np.hypot(.90,9.81*travel)
                        diameter=2*np.sqrt(self.flow[i]*1e-6/(pi*speed))
                        self.flow_widths[i]=(diameter*np.linspace(1.,.58,len(travel))).tolist()
                    along_wall=crosses_mouth and radius>=JAR_RADIUS-.012
                    heappush(self.arrivals[i],(self.t+air_time,flow,tuple(trajectory[-1]),along_wall))
                    self.in_transit[i]+=flow
                else:
                    self.spilled[i]+=flow
            while self.arrivals[i] and self.arrivals[i][0][0]<=self.t:
                _,volume,world_impact,along_wall=heappop(self.arrivals[i])
                self.in_transit[i]=max(0.,self.in_transit[i]-volume)
                impact=np.asarray(world_impact)-self.jar_xyz[i]
                jar=bodies.get(JARS[i])
                if jar is not None:
                    impact=jar[1].T@impact
                # A falling parcel keeps its world-space position if the jar moves.
                if not (JAR_FLOOR<=impact[2]<=JAR_RIM and np.linalg.norm(impact[:2])<JAR_RADIUS):
                    self.spilled[i]+=volume
                    continue
                self.added[i]+=volume
                if along_wall:
                    self.wall_dose[i]+=volume
                if not packets or self.t-packets[-1][0]>.15:
                    amplitude=min(.00032,.00008+.000014*volume/dt)
                    packets.append((self.t,impact[:2],amplitude))

    def alum_dose_ratio(self):
        strength=self.cfg.get("alum_concentration_scale",1.)
        return strength*self.added[0]/self.cfg["dose_ml"]

    def floc_maturity(self):
        if self.started is None:
            return 0.
        elapsed=self.t-self.started if self.stopped is None else self.stopped-self.started
        rapid=self.cfg["rapid_s"]
        mixing=rapid+self.cfg["slow_s"]
        progress=min(1.,elapsed/mixing)
        return min(1.,self.alum_dose_ratio())*(.20*progress+.80*smoothstep(progress))

    def settling_state(self,index):
        window=self.cfg["settling_s"]
        dose=self.alum_dose_ratio() if index==0 else 0.
        reacted=min(1.,dose)
        excess=max(0.,dose-1.)
        age=min(self.settling_seconds,window)
        # A larger alum dose forms a bulkier bed of aggregates in this model.
        # Fine untreated particles stay suspended on the five-second time scale.
        time_constant=window*8./(1.+49.*dose)
        if dose>0.:
            # Preserve the endpoint while spreading aggregate descent over the observed window.
            maturity=self.floc_maturity()
            fraction=(1-exp(-2.1*(age/window)**1.35))/(1-exp(-2.1))
            fall=(1-exp(-window/time_constant))*fraction*maturity
        else:
            fall=1-exp(-age/time_constant)
        deposit=fall*(.00055+.00345*reacted+.0014*excess)
        clarity=fall*min(.97,.19+.72*reacted+.06*excess)
        return fall,deposit,clarity

    def render(self,bodies):
        if self.lamp_started is not None:
            light=smoothstep((self.t-self.lamp_started)/BACKLIGHT_RAMP_S)
            UsdLux.RectLight.Get(self.s,MIXER+"/BackLamp").GetIntensityAttr().Set(float(68.*light))
            diffuser=UsdShade.Shader.Get(self.s,MIXER+"/DiffuserOff/Preview")
            glow=diffuser.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f)
            glow.Set(Gf.Vec3f(.075*light,.082*light,.088*light))
        for i,cup in enumerate(self.dose_paths):
            normal=bodies[cup][1][2] if cup in bodies else (0.,0.,1.)
            self.cup_liquid[i].update(self.dose[i],normal)
            stream,flow=self.stream[i],self.flow_segments[i]
            stream.GetVisibilityAttr().Set("inherited" if flow is not None else "invisible")
            if flow is not None:
                stream.GetPointsAttr().Set(usda_array(flow))
                stream.GetWidthsAttr().Set(self.flow_widths[i])
        for i in range(len(JARS)):
            capacity=self.initial_volume[i]+self.added[i]
            surface=self.liquid_surfaces[i]
            rpm=self.rpm[i]
            spin=.004*min(1,(rpm/120)**2)*(surface.radial/surface.radius)**2
            waves=wave_height(surface.xy,surface.radius,self.ripples[i],self.t)
            normal=bodies[JARS[i]][1][2] if JARS[i] in bodies else (0.,0.,1.)
            surface.update(capacity,normal,disturbance=spin+waves)
            z=surface.level
            growth=self.floc_maturity() if i==0 else .04
            visible=smoothstep((1.24*growth-FLOC_APPEARANCE)/.34)
            fall,bed_height,mix=self.settling_state(i)
            theta=self.floc_spin[i]
            c,s=np.cos(theta),np.sin(theta)
            xy=SAMPLE_XY@np.array([[c,-s],[s,c]])
            # Larger aggregates reach the bed first. Their visible volume transfers to the deposit.
            remaining=np.maximum(0.,SAMPLE_Z-fall*FLOC_MOBILITY)
            height=JAR_FLOOR+(z-JAR_FLOOR)*remaining
            self.flocs[i].GetPointsAttr().Set(usda_array(np.c_[xy,height]))
            near_bed=smoothstep(remaining/.065)
            diameter=FLOCS*(.075+1.18*visible)*near_bed
            self.flocs[i].GetWidthsAttr().Set(np.maximum(.00001,diameter).tolist())
            bed=self.bed[i]
            bed.GetHeightAttr().Set(max(.00005,bed_height))
            bed.GetOrderedXformOps()[0].Set(Gf.Vec3d(0,0,JAR_FLOOR+bed_height/2))
            bed.GetVisibilityAttr().Set("inherited" if bed_height>.0001 else "invisible")
            # The footprint and color develop as suspended particles accumulate.
            coverage=1.-exp(-bed_height/.0014)
            bed.GetRadiusAttr().Set((JAR_RADIUS-.0007)*max(.03,coverage**.5))
            compaction=smoothstep(bed_height/.0035)
            bed_color=(.54-.11*compaction,.51-.17*compaction,.45-.21*compaction)
            self.bed_color[i].Set(Gf.Vec3f(*bed_color))
            shader=self.optics[i]
            # Warm suspended aggregates accumulate during mixing, then settle out.
            suspended=growth*(1.-fall) if i==0 else 0.
            extinction=KAOLIN_EXTINCTION_M*(1.-.84*mix)+FLOC_EXTINCTION_M*suspended
            transmission=np.exp(-extinction*SUSPENSION_DEPTH_M)
            scatter=KAOLIN_SCATTER*(1.-FLOC_SCATTER_LOSS*suspended)
            shader.GetInput("specular_transmission_color").Set(Gf.Vec3f(*transmission))
            shader.GetInput("specular_transmission_scattering_color").Set(Gf.Vec3f(*scatter))
        if self.cfg.get("accelerated_timing",False):
            remaining=0 if self.stopped is not None else self.cfg["timer_min"]
        else:
            remaining=self.cfg["timer_min"] if self.started is None else max(
                0,ceil(self.cfg["timer_min"]-(self.t-self.started)/60))
        display=(int(round(float(np.mean(self.rpm)))) if self.started is not None else self.setpoint,remaining)
        if display!=self.led_state:
            for row,num in enumerate(display):
                digits=f"{num:>3}"
                for d,value in enumerate(digits):
                    lit="" if value==" " else SEGMENTS[int(value)]
                    for a in "abcdefg":
                        self.leds[row,d,a].Bind(self.led_on if a in lit else self.led_off)
            self.led_state=display
