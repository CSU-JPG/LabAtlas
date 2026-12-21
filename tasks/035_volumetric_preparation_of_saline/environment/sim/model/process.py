"""Conserve measured solution and salt in a contact- and geometry-gated process model."""
import math
import numpy as np

from .liquid import instruments
from .wash import Chamber, SqueezeTravel

class Solution:
    def __init__(self, runtime):
        self.r=runtime
        self.cfg=runtime.config["experiment"]
        self.vessels=instruments()
        self.water={"wash":self.cfg["wash_water_ml"],"rinse":28.,"beaker":0.,
                    "funnel":0.,"flask":0.,"dropper":0.,"in_flight":0.,"spilled":0.}
        if "makeup" in runtime.bodies:
            self.vessels["makeup"]=self.vessels["rinse"]
            self.water["makeup"]=self.cfg.get("prepared_makeup_water_ml",15.)
        self.initial_makeup_ml = self.water.get("makeup", 0.)
        self.wash_delivered_ml = {}
        self.poured_to_funnel_ml = dict.fromkeys(("beaker", "rinse"), 0.)
        self.salt=dict.fromkeys(self.water,0.)
        self.undissolved=self.cfg["salt_g"]
        self.rod_filmg=0.
        self.rod_film_ml=0.
        self.rod_rinsed_g=0.
        self.wet_rod=False
        self.rinse_immersion_s=0.
        self.intent=None
        self.transfers=[]
        self.stream=None
        self.stir_angle=0.
        self.previous_tip=None
        self.previous_tip_time=None
        self.flask_mix_turns=0
        self.inverted=False
        self.was_seated=False
        self._capture_openings()
        self.wash_travel = SqueezeTravel(runtime)
        self.wash_chamber = Chamber(onset_mm=.9, full_mm=8., capacity_ml=16., dt=runtime.dt)
        self.drops=0
        self.active_drop=None

    def _capture_openings(self):
        def usd(name,key):
            return np.array(self.r.stage.GetPrimAtPath(self.r.meta["objects"][name]["path"]).GetAttribute(key).Get())
        self.wash_outlet=usd("wash","washbottle:nozzleLocal")
        self.wash_direction=usd("wash","washbottle:nozzleDirectionLocal")
        self.squeeze_band=usd("wash","washbottle:squeezeBandZ")

    def _event(self,name,**info):
        self.transfers.append({"event":name,"time_s":self.r.steps*self.r.dt,**info})

    def move(self,source,target,amount):
        volume=min(self.water[source],max(0.,amount))
        if volume>0:
            mass=self.salt[source]*volume/self.water[source]
            self.water[source]-=volume
            self.salt[source]-=mass
            self.water[target]+=volume
            self.salt[target]+=mass
        return volume

    def opposing(self,item):
        digits=self.r.contact_fingers(item,.045)
        return "thumb" in digits and any(k!="thumb" and v>=.02 for k,v in digits.items())

    def flask_held(self,window=.05):
        glass=self.r.contact_fingers("flask",window)
        cap=self.r.contact_fingers("stopper",window)
        layout=self.r.config["layout"]
        alternate=layout.get("flask_index_retains_stopper")
        handoff=layout.get("flask_allow_cap_finger_handoff") and self.flask_mix_turns>=3
        flexible=layout.get("flask_flexible_retention_contact")
        if (flexible and cap.get("thumb",0.)<.65 and self.seated() and glass.get("thumb",0.)>.18):
            upright_support=(flexible is True or self.flask_mix_turns>=1
                             or (self.r.pose("flask")[1].apply([0.,0.,1.])[2]>.765
                                 and min(cap.get("index_finger",0.),cap.get("middle_finger",0.))>8.))
            for pad in (("index_finger","middle_finger","ring_finger") if upright_support else ()):
                opposing=max((value for digit,value in glass.items() if digit not in (pad,"thumb")),default=0.)
                if cap.get(pad,0.)>.65 and opposing>.18:
                    return True
        if alternate or handoff and cap.get("thumb",0.)<.5:
            other=max((force for name,force in glass.items() if name in ("middle_finger","ring_finger","pinky")),
                      default=0.)
            needed=.14 if alternate else .65
            blocked_cap=self.seated() and cap.get("index_finger",0.)>needed
            supported=blocked_cap and glass.get("thumb",0.)>.18 and other>.18
            if supported or alternate:
                return supported
        if cap.get("thumb",0.)<=.02 or not self.seated():
            return False
        if (layout.get("flask_measure_neck_opposition") and cap.get("thumb",0.)>.65
                and glass.get("thumb",0.)>.45):
            opposite=self.r.opposed_flask_pads(seconds=min(window,.045))
            if opposite is not None and opposite[0]<-.30:
                return True
        support=[value for finger,value in glass.items() if finger!="thumb"]
        if self.r.config["layout"].get("flask_neck_wrap"):
            return cap.get("thumb",0.)>.12 and sum(value>.18 for value in support)>=2
        if sum(value>.02 for value in support)>=2:
            return True
        if layout.get("flask_cap_pinch_support"):
            # The cap pinch bears vertical load while a separate pad supports the glass neck.
            opposing=cap.get("index_finger",0.)
            if layout.get("flask_track_loaded_cap_pad") and not glass.get("middle_finger",0.)>.065:
                opposing=max(opposing,cap.get("middle_finger",0.))
            return cap.get("thumb",0.)>.5 and opposing>.5 and max(support,default=0.)>.065
        return False

    def hit(self,entry,origin,direction):
        p,r=self.r.pose(entry)
        center={"beaker":.072,"rinse":.072,"funnel":.09713,"flask":.170}[entry]
        radius={"beaker":.0238,"rinse":.0238,"funnel":.0238,"flask":.0074}[entry]
        opening=p+r.apply([0,0,center])
        n=r.apply([0,0,1])
        alignment=float(np.dot(direction,n))
        if alignment>-.2:
            return None
        distance=float(np.dot(opening-origin,n)/alignment)
        if not -.001<=distance<=.160:
            return None
        target=origin+distance*direction
        if np.linalg.norm(target-opening)>radius-.0005:
            return None
        return target

    def stir(self):
        bp,br=self.r.pose("beaker")
        rp,rr=self.r.pose("rod")
        ends=rp+rr.apply([[-.097,0,.003],[.097,0,.003]])
        tip=br.inv().apply(ends[np.argmin(ends[:,2])]-bp)
        level=self.vessels["beaker"].upright_level(self.water["beaker"])
        valid=(self.water["beaker"]>=38 and .006<=tip[2]<=level-.002
               and .005<np.linalg.norm(tip[:2])<.020 and self.opposing("rod"))
        if valid and self.previous_tip is not None:
            a=math.atan2(tip[1],tip[0])
            b=math.atan2(self.previous_tip[1],self.previous_tip[0])
            phase=(a-b+math.pi)%(2*math.pi)-math.pi
            if abs(phase)<.18:
                self.stir_angle+=phase
                # Illustrative transfer with mixing only while a submerged tip moves.
                amount=min(self.undissolved,abs(phase)/(8*math.pi)*self.cfg["salt_g"])
                self.undissolved-=amount
                self.salt["beaker"]+=amount
        self.previous_tip=tip if valid else None

    def seated(self):
        fp,fr=self.r.pose("flask")
        sp,sr=self.r.pose("stopper")
        offset=fr.inv().apply(sp-fp)
        paths=tuple(sorted(self.r.meta["objects"][name]["path"] for name in ("flask","stopper")))
        contact=self.r.contacts.get(paths)
        engaged=(contact is not None and self.r.steps-contact[0]<=round(.10*self.r.hz)
                 and .1495<=offset[2]<=.15515)
        return (np.linalg.norm(offset[:2])<.0018
                and (abs(offset[2]-.152)<.0025 or engaged)
                and np.dot(fr.apply([0,0,1]),sr.apply([0,0,1]))>.995)

    def update_rod_washings(self,dt):
        if self.rod_rinsed_g>0:
            return
        p,q=self.r.pose("rod")
        ends=p+q.apply([[-.097,0,.003],[.097,0,.003]])
        tip=ends[np.argmin(ends[:,2])]
        if self.rod_film_ml<=0 and self.water["beaker"]>38 and self.salt["beaker"]>.08:
            position,rotation=self.r.pose("beaker")
            local=rotation.inv().apply(tip-position)
            level=self.vessels["beaker"].upright_level(self.water["beaker"])
            inside=np.linalg.norm(local[:2])<.022
            if inside and .006<=local[2]<level-.002 and self.opposing("rod"):
                self.wet_rod=True
            if self.wet_rod and inside and local[2]>level+.004 and self.opposing("rod"):
                # A 20 mm wetted shaft and button carry a small draining liquid film.
                volume=.032
                mass=self.salt["beaker"]*volume/self.water["beaker"]
                self.water["beaker"]-=volume
                self.salt["beaker"]-=mass
                self.rod_film_ml=volume
                self.rod_filmg=mass
                self._event("rod_film_lifted",volume_ml=volume,salt_g=mass)
        if self.rod_film_ml>0:
            p,q=self.r.pose("rinse")
            local=q.inv().apply(tip-p)
            level=self.vessels["rinse"].upright_level(self.water["rinse"])
            if np.linalg.norm(local[:2])<.022 and .004<=local[2]<level-.002:
                self.rinse_immersion_s+=dt
            else:
                self.rinse_immersion_s=0.
            if self.rinse_immersion_s>=.36:
                self.water["rinse"]+=self.rod_film_ml
                self.salt["rinse"]+=self.rod_filmg
                self.rod_rinsed_g=self.rod_filmg
                self._event("rod_rinse_recovered",volume_ml=self.rod_film_ml,salt_g=self.rod_filmg)
                self.rod_film_ml=0.
                self.rod_filmg=0.

    def dispense_wash(self):
        r = self.r
        position, rotation = r.pose("wash")
        travel = self.wash_travel.read(position, rotation, self.squeeze_band)
        volume = self.wash_chamber.step(travel)
        if volume <= 0:
            return
        nozzle = position + rotation.apply(self.wash_outlet)
        direction = rotation.apply(self.wash_direction)
        target, landing = "spilled", nozzle + .16 * direction
        distance = math.inf
        for vessel in ("beaker", "rinse", "funnel", "flask"):
            point = self.hit(vessel, nozzle, direction)
            if point is None or (vessel == "flask" and self.seated()):
                continue
            gap = float(np.linalg.norm(point - nozzle))
            if gap < distance:
                target, landing, distance = vessel, point, gap
        moved = self.move("wash", target, volume)
        if not moved:
            return
        if target != "spilled":
            self.wash_delivered_ml[target] = self.wash_delivered_ml.get(target, 0.0) + moved
        self.stream = (nozzle, landing, moved / r.dt)

    def tick(self):
        r=self.r
        dt=r.dt
        self.stream=None
        if self.active_drop is not None and r.steps*dt>=self.active_drop["arrival_s"]:
            self.move("in_flight","flask",self.active_drop["amount_ml"])
            self._event("drop_landed",volume_ml=self.active_drop["amount_ml"])
            self.drops+=1
            self.active_drop=None
        if self.water["beaker"]>38:
            self.stir()
        if self.cfg.get("recover_rod_washings") and r.steps%4==0:
            self.update_rod_washings(dt*4)
        self.dispense_wash()
        for source in ("beaker","rinse"):
            if self.water[source]>0:
                bp,br=r.pose(source)
                up=br.inv().apply([0,0,1])
                if up[2]<.85:
                    rim=self.vessels[source].outlet
                    excess=self.water[source]-self.vessels[source].volume(up,np.dot(rim,up))
                    nozzle=bp+br.apply(rim)
                    landing=self.hit("funnel",nozzle,np.array([0,0,-1.]))
                    if excess>0:
                        ml=self.move(source,"funnel" if landing is not None else "spilled",min(excess,32.*dt))
                        if ml and landing is not None:
                            self.poured_to_funnel_ml[source] += ml
                            self.stream=(nozzle,landing,ml/dt)
        if self.water["funnel"]>0:
            p,_=r.pose("funnel")
            fp,fr=r.pose("flask")
            z=fr.inv().apply(p-fp)
            if np.linalg.norm(z[:2])<.006 and .135<=z[2]<=.176:
                self.move("funnel","flask",18.*dt)
        if self.intent and self.intent[0]=="drop" and self.opposing("dropper"):
            _,kind,limit,*source=self.intent
            p,rotation=r.pose("dropper")
            if kind=="aspirate":
                vessel=source[0] if source else "rinse"
                rp,rr=r.pose(vessel)
                tip=rr.inv().apply(p-rp)
                if np.linalg.norm(tip[:2])<.022 and .005<tip[2]<self.vessels[vessel].upright_level(self.water[vessel]):
                    self.move(vessel,"dropper",min(limit-self.water["dropper"],.75*dt))
            elif (self.water["flask"]<limit-1e-6 and self.water["dropper"]>0
                  and self.hit("flask",p,np.array([0.,0.,-1.])) is not None):
                if r.steps%48==0 and self.active_drop is None:
                    amount=self.move("dropper","in_flight",min(.043,limit-self.water["flask"]))
                    if amount:
                        flask,orientation=r.pose("flask")
                        surface=self.vessels["flask"].upright_level(self.water["flask"])
                        destination=flask+orientation.apply([0,0,surface])
                        distance=max(.001,p[2]-destination[2])
                        now=r.steps*dt
                        self.active_drop={"position":p.copy(),"amount_ml":amount,
                                          "released_s":now,"arrival_s":now+math.sqrt(2*distance/9.81)}
                        self._event("drop_released",volume_ml=amount)
        if self.water["flask"] > 0. and self.salt["flask"] > 0. and self.seated():
            _,fr=r.pose("flask")
            cosine=fr.apply([0,0,1])[2]
            controlled=self.flask_held(.12)
            if controlled and cosine<-.97:
                self.inverted=True
            if controlled and cosine>.96 and self.inverted:
                self.flask_mix_turns+=1
                self.inverted=False
        else:
            self.inverted=False

    def state(self):
        solute=sum(self.salt.values())+self.undissolved+self.rod_filmg
        if abs(solute-self.cfg["salt_g"])>1e-7:
            raise RuntimeError(f"Unaccounted NaCl: {solute:.9f} g")
        return {"volume_ml":dict(self.water),"dissolved_g":dict(self.salt),
                "undissolved_g":self.undissolved,"stir_turns":abs(self.stir_angle)/(2*math.pi),
                "drop_count":self.drops,"stopper_seated":bool(self.seated()),
                "inversions":self.flask_mix_turns,"rod_rinsed_g":self.rod_rinsed_g,"rod_film_g":self.rod_filmg,
                "rod_film_ml":self.rod_film_ml,"flask_level_z_m":self.vessels["flask"].upright_level(self.water["flask"]),
                "concentration_g_L":1000*self.salt["flask"]/self.water["flask"] if self.water["flask"]>1e-12 else None}
