from collections import defaultdict
from math import radians

import numpy as np
from pxr import Gf, PhysicsSchemaTools, UsdGeom, UsdLux, UsdShade
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

ARM = "/World/UR5eShadow"
HAND = ARM + "/Hand"
PALM = HAND + "/robot0_palm"
INDEX_PATH = HAND + "/robot0_ffdistal"
APPARATUS = "/World/Trainer"
LAB = "/World/Laboratory"
FIXTURE = "/World/LiftBase"

BUTTONS = {"Lamp": (.102, -.129, .091)}

LED = (.012, .018, .350)

PIVOT=(-.168,.018,.170)

INDEX_Y=-.135

INDEX_THICKNESS=.006

PIN_CONTACT_FRONT=-.1399

UNLOCK_TRAVEL=.0085

PIN_CLEAR_TRAVEL=INDEX_Y+INDEX_THICKNESS/2-PIN_CONTACT_FRONT

ENGAGED_TRAVEL=.0013

class Contacts:
    def __init__(self,dt):
        import omni.physx

        self.dt=dt
        self.names={}
        self.forces=defaultdict(float)
        self.unexpected=None
        self.maximum=0.
        self.initial_self_contact=None
        self.time=0.
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def read(self,headers,points):
        for header in headers:
            if not header.num_contact_data:
                continue
            pair=[]
            for actor in (header.actor0,header.actor1,header.collider0,header.collider1):
                if actor not in self.names:
                    self.names[actor]=str(PhysicsSchemaTools.intToSdfPath(actor))
                pair.append(self.names[actor])

            def hits(root):
                return any(path==root or path.startswith(root+"/") for path in pair)

            if not hits(ARM):
                continue
            rows=points[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]
            force=sum(abs(float(np.dot(row.impulse,row.normal)))/self.dt for row in rows)
            if self.time==0. and all(path.startswith(ARM+"/") for path in pair[:2]):
                if self.initial_self_contact is None or force>self.initial_self_contact[0]:
                    self.initial_self_contact=(force,pair)
            folded_wrist=hits(HAND+"/robot0_forearm") and any(
                hits(ARM+"/"+link) for link in ("wrist_2_link","wrist_1_link","forearm_link","upper_arm_link"))
            key=next((name for name in BUTTONS if hits(APPARATUS+"/"+name)),None)
            if key and hits(INDEX_PATH):
                self.forces[key]+=force
            elif hits(APPARATUS+"/ThumbLatch/Collider_ThumbCap") and hits(HAND+"/robot0_thdistal"):
                self.forces["Thumb"]+=force
                self.forces["ThumbAxial"]+=sum(abs(float(np.dot(row.impulse,row.normal))*row.normal[1])/self.dt
                                               for row in rows)
            elif hits(APPARATUS+"/ThumbLatch/Collider_ThumbCap") and hits(HAND+"/robot0_thmiddle"):
                self.forces["ThumbMiddle"]+=force
            elif hits(APPARATUS+"/Panel/Collider_Grip") and hits(HAND):
                digits=("ff","mf","rf","lf","th")
                digit=next((d for d in digits if any(p.startswith(HAND+"/robot0_"+d) for p in pair)),None)
                if digit:
                    self.forces["grip_"+digit]+=force
            elif (folded_wrist or hits(APPARATUS) or hits(LAB) or hits(FIXTURE)) and not (
                    hits(ARM+"/base_link") and hits(FIXTURE)) and force>self.maximum:
                self.maximum=force
                self.unexpected={"time_s":round(self.time,5),"pair":pair,"normal_force_N":force}

class Instrument:
    """Sample a Lambertian LED matrix and solve the fixed-resistance PV load line."""
    def __init__(self,stage,cfg):
        self.cfg=cfg
        self.lamp=False
        self.latched=set()
        self.events=[]
        self.voltage=0.
        self.led_rotation=Rotation.from_euler("y",45,degrees=True)
        self.led_normal=self.led_rotation.apply([0.,0.,-1.])
        self.emitters=np.asarray(LED)+self.led_rotation.apply(
            [(x,y,-.0065) for x in np.linspace(-.0663,.0663,18) for y in np.linspace(-.0396,.0396,9)])
        self.receivers=np.array([(x,y,0.) for x in np.linspace(-.066,.066,7)
                                 for y in np.linspace(-.042,.042,5)])
        self.normal_irradiance=self.irradiance(Rotation.from_euler("y",45,degrees=True))
        self.light=UsdLux.RectLight.Get(stage,APPARATUS+"/TaskLED")
        self.segments=[]
        self.led_shaders=[]
        for prim in stage.Traverse():
            name=prim.GetParent().GetName() if prim.IsA(UsdGeom.Mesh) else prim.GetName()
            if name.startswith("Digit") and "Segment" in name and prim.IsA(UsdGeom.Mesh):
                tokens=name.removeprefix("Digit").split("Segment")
                if all(token.isdigit() for token in tokens):
                    self.segments.append((int(tokens[0]),int(tokens[1]),prim))
            if name=="LED_die_window" and prim.IsA(UsdShade.Material):
                for child in prim.GetChildren():
                    if child.IsA(UsdShade.Shader):
                        self.led_shaders.append(UsdShade.Shader(child))
        self.off=UsdShade.Material.Define(stage,APPARATUS+"/MeterSegmentOff")
        self.on=UsdShade.Material.Define(stage,APPARATUS+"/MeterSegmentOn")
        for mat,color,emission in ((self.off,(.012,.032,.023),(0.,0.,0.)),
                                   (self.on,(.14,.78,.34),(.10,1.3,.34))):
            source=UsdShade.Shader.Define(stage,mat.GetPath().AppendChild("Surface"))
            source.CreateIdAttr("UsdPreviewSurface")
            from pxr import Sdf
            source.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            source.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
            mat.CreateSurfaceOutput().ConnectToSource(source.ConnectableAPI(),"surface")
        self.current_digits=None
        self.display(0.)

    def irradiance(self,rotation):
        center=np.asarray(PIVOT)
        points=center+rotation.apply(self.receivers+[0.,0.,.0051])
        rays=self.emitters[None,:,:]-points[:,None,:]
        r2=np.einsum("ijk,ijk->ij",rays,rays)
        directions=rays/np.sqrt(r2)[...,None]
        receiver=rotation.apply([0.,0.,1.])
        outgoing=np.maximum(0.,directions@(-self.led_normal))
        incoming=np.maximum(0.,directions@receiver)
        return float(np.mean(outgoing*incoming/r2))

    def electrical_target(self,relative):
        c=self.cfg
        generated=c["reference_photocurrent_a"]*(relative+c["ambient_fraction"])
        diode=c["diode_saturation_a"]
        thermal=c["diode_thermal_voltage_v"]
        conductance=1/c["load_ohm"]+1/c["shunt_ohm"]
        return brentq(lambda v: diode*np.expm1(v/thermal)+v*conductance-generated,0.,12.)

    def display(self,value):
        text=f"{min(value,9.99):.2f}".replace(".","")
        if text==self.current_digits:
            return
        self.current_digits=text
        codes=("012345","12","01346","01236","1256","02356","023456","012","0123456","012356")
        for digit,segment,prim in self.segments:
            mat=self.on if str(segment) in codes[int(text[digit])] else self.off
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    def switch(self,depths,forces,now):
        c=self.cfg
        for key in BUTTONS:
            if depths[key]<=c["release_travel_m"]:
                self.latched.discard(key)
            if (key in self.latched or depths[key]<c["trigger_travel_m"] or
                forces[key]<c["contact_threshold_n"]):
                continue
            self.latched.add(key)
            self.events.append({"name":key,"time_s":round(now,4),"depth_m":depths[key],"force_N":forces[key]})
            self.lamp=not self.lamp
            self.light.GetIntensityAttr().Set(19. if self.lamp else 0.)
            from pxr import Sdf
            for shader in self.led_shaders:
                shader.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set(
                    Gf.Vec3f(.9,.54,1.7) if self.lamp else Gf.Vec3f(0.))

    def advance(self,dt,rotation,draw):
        relative=self.irradiance(rotation)/self.normal_irradiance if self.lamp else 0.
        equilibrium=self.electrical_target(relative)
        self.voltage+=(equilibrium-self.voltage)*(-np.expm1(-dt/.085))
        if draw:
            self.display(self.voltage)
        return relative

