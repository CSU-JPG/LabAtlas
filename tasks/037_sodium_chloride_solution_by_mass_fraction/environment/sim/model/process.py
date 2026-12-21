"""Conservative material transfer from measured rigid-body poses and contact loads."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import BEAKERS, BOTTLES, CYLINDERS
from .salt_stock import SaltStock

GRAVITY = 9.81
Z = np.array([0.,0.,1.])
BEAKER_SPOUT = (-.0304056,-.0304056,.0879999995)
PACKET_GRAVITY = np.array([0.,0.,-GRAVITY])
N_STRIPS = 96
STRIPS = (np.arange(N_STRIPS)+.5)*2/N_STRIPS-1
STRIP_WEIGHTS = np.sqrt(1-STRIPS*STRIPS)
STRIP_WEIGHTS /= STRIP_WEIGHTS.sum()


@dataclass(frozen=True)
class Vessel:
    mouth_z: float
    mouth_radius: float
    inner_radius: float
    floor_z: float
    spout: tuple[float,float,float] | None = None

    def capacity_below_spout(self, local_up):
        """Integrate the cylinder under a gravity plane passing through the spout."""
        slope=float(np.linalg.norm(local_up[:2]))
        height=self.mouth_z-self.floor_z
        area=math.pi*self.inner_radius**2
        tip=np.asarray(self.spout)
        center=float(np.dot(tip,local_up))-local_up[2]*self.floor_z
        strip_height=center-self.inner_radius*slope*STRIPS
        if local_up[2]>1e-7:
            depth=np.clip(strip_height/local_up[2],0,height)
        elif local_up[2]<-1e-7:
            depth=height-np.clip(strip_height/local_up[2],0,height)
        else:
            depth=height*(strip_height>=0)
        return float(1e6*area*np.dot(depth,STRIP_WEIGHTS))

    def angle_for_residual(self, residual_ml):
        radial=np.asarray(self.spout[:2],dtype=float)
        radial/=np.linalg.norm(radial)
        left,right=0.,math.radians(110)
        for _ in range(32):
            angle=(left+right)/2
            up=np.r_[-radial*math.sin(angle),math.cos(angle)]
            if self.capacity_below_spout(up)>residual_ml:
                left=angle
            else:
                right=angle
        return (left+right)/2


VESSELS = ({name:Vessel(.088,.033,.0343,.004,BEAKER_SPOUT) for name in BEAKERS}
           | {name:Vessel(.1886,.0094,.0105,.008,(-.0142,0.,.1886)) for name in CYLINDERS}
           | {name:Vessel(.091,.0123,.0238,.0038) for name in BOTTLES}
           | {"boat":Vessel(.02286,.031,.035,.00065)})
OUTLETS = {n:v.spout for n,v in VESSELS.items() if v.spout}
OUTLETS.update(spoon=(-.0895,0.,.0101),boat=(-.040,0.,.02286))


@dataclass
class Amount:
    water: float = 0.
    dissolved: float = 0.
    solid: float = 0.

    @property
    def total(self):
        return self.water+self.dissolved+self.solid

    @property
    def concentration(self):
        liquid=self.water+self.dissolved
        return self.dissolved/liquid if liquid else 0.

    def add(self, other, sign=1):
        self.water+=sign*other.water
        self.dissolved+=sign*other.dissolved
        self.solid+=sign*other.solid

    def row(self):
        return [float(self.water),float(self.dissolved),float(self.solid)]


@dataclass
class Parcel:
    name: str
    amount: Amount
    start: int
    origin: np.ndarray
    velocity: np.ndarray
    receiver: str | None
    arrival: float
    landing: np.ndarray
    gap: float
    radial_margin: float
    departure_clearance: float

    def point(self, seconds):
        return self.origin+self.velocity*seconds+.5*PACKET_GRAVITY*seconds**2


class Scale:
    """Read vertical pan reaction force with the KERN 0.01 g display step."""
    def __init__(self, cfg, hz):
        self.resolution=cfg["scale_resolution_g"]
        self.stability=cfg["scale_stability_s"]
        self.read_buffer=deque(maxlen=max(2,hz//8))
        self.last_force=0.
        self.tare=0.
        self.zeroed=False
        self.gross=0.
        self.net=0.
        self.button_travel=0.
        self.tare_event=None
        self.hz=hz

    def observe(self, tick, force_n, travel_m, button_contact_n):
        self.last_force=force_n
        self.read_buffer.append(max(0.,force_n)*1000/GRAVITY)
        self.gross=float(np.mean(self.read_buffer))
        self.button_travel=travel_m
        if (not self.zeroed and travel_m>.00009 and button_contact_n>.035
                and len(self.read_buffer)==self.read_buffer.maxlen
                and np.ptp(self.read_buffer)<.07 and self.gross>.4):
            self.tare=self.gross
            self.zeroed=True
            self.tare_event={"tick":tick,"load_n":force_n,"tare_g":self.tare,
                             "button_travel_m":travel_m,"finger_contact_n":button_contact_n}
        self.net=float(round((self.gross-self.tare)/self.resolution)*self.resolution)

    def settled(self):
        return len(self.read_buffer)==self.read_buffer.maxlen and np.ptp(self.read_buffer)<.065


class Process:
    """Rigid vessels drive bulk salt parcels, liquid parcels, and mixing exposure."""
    def __init__(self,cfg,hz):
        self.hz=hz
        self.dt=1/hz
        self.tick=0
        self.cfg=cfg
        self.contents={n:Amount() for n in (*VESSELS,"spoon")}
        self.stock=SaltStock(cfg,hz)
        self.contents["salt_stock"]=Amount(solid=self.stock.initial_g)
        self.contents["spoon"].solid=0.
        self.contents["water"].water=cfg["water_initial_g"]
        self.initial=Amount(water=cfg["water_initial_g"],solid=self.stock.initial_g)
        self.spilled=Amount()
        self.parcels=[]
        self.exposure={"stock":0.,"diluted":0.}
        self.immersed=dict.fromkeys(self.exposure,False)
        self.last_tip={}
        self.mix_events={}
        self.last_rate={n:0. for n in OUTLETS}
        self.streams={}
        self.accumulated_transfers={}
        self.stir_started={}
        self.finished_mix={}
        self.recipe={"stock":cfg["dissolve_travel_m"],"diluted":cfg["mix_travel_m"]}

    def density(self,name):
        c=self.contents[name].concentration
        water=self.cfg["water_density_g_ml"]
        return water+(self.cfg["stock_density_g_ml"]-water)*(c/.06)

    def volume(self,name):
        mass=self.contents[name]
        return (mass.water+mass.dissolved)/self.density(name)

    def meniscus(self,name,poses,velocities):
        vessel=VESSELS[name]
        if poses[name][1].apply(Z)[2]<.9998 or np.linalg.norm(velocities[name][:3])>.010:
            return None
        surface=vessel.floor_z + self.volume(name)/(1e6*math.pi*vessel.inner_radius**2)
        # The marks and the virtual optical read use the same floor and bore.
        return {"height_m":float(surface),
                "observed_ml":float((surface-vessel.floor_z)*math.pi*vessel.inner_radius**2*1e6)}

    def _outlet(self,name,rotation):
        local_up=rotation.inv().apply(Z)
        outlet=np.array(OUTLETS[name])
        az=float(np.linalg.norm(local_up[:2]))
        radial=outlet[:2]/np.linalg.norm(outlet[:2])
        aligned=float(-np.dot(local_up[:2],radial)/max(az,1e-9))
        if name in ("spoon","boat"):
            angle=math.degrees(math.atan2(az,local_up[2]))
            if aligned<.45:
                return outlet,0.
            retained=(self.stock.retained_ml(rotation)*self.stock.bulk
                      if name=="spoon" else max(0.,5.0-.135*max(0.,angle-28)))
            surplus=self.contents[name].solid-retained
            rate=min(4.6 if name=="boat" else 2.8,3.7*math.sqrt(max(0.,surplus)))
            return outlet,min(max(0.,surplus)/self.dt,rate)
        if aligned<.70 and az>.001:
            outlet[:2]=-local_up[:2]/az*VESSELS[name].inner_radius
        vessel=VESSELS[name]
        if az<.07 and local_up[2]>0:
            return outlet,0.
        if aligned<.70:
            vessel=Vessel(vessel.mouth_z,vessel.mouth_radius,vessel.inner_radius,
                          vessel.floor_z,tuple(outlet))
        excess=self.volume(name)-vessel.capacity_below_spout(local_up)
        if excess<=0:
            return outlet,0.
        rate=min(33.,8.5*math.sqrt(excess))
        return outlet,min(excess/self.dt,rate)

    def pending(self,name,receiver):
        return sum(p.amount.total for p in self.parcels if p.name==name and p.receiver==receiver)

    def _receiver(self,origin,velocity,source,poses):
        targets=("boat","stock") if source in ("spoon","boat") else (*BEAKERS,*CYLINDERS,*BOTTLES)
        best=None
        for n in targets:
            if n==source:
                continue
            v=VESSELS[n]
            p,r=poses[n]
            up=r.apply(Z)
            if up[2]<.97:
                continue
            center=p+r.apply([0.,0.,v.mouth_z])
            gap=float(np.dot(origin-center,up))
            if not 0.<gap<.50:
                continue
            speed=float(np.dot(velocity,up))
            t=(speed+math.sqrt(speed*speed+2*GRAVITY*up[2]*gap))/(GRAVITY*up[2])
            point=origin+velocity*t+.5*PACKET_GRAVITY*t*t
            radial=float(np.linalg.norm((r.inv().apply(point-center))[:2]))
            margin=v.mouth_radius-radial
            if margin>.001 and (best is None or t<best[1]):
                best=(n,t,point,gap,margin)
        return best if best is not None else (None,.22,origin+velocity*.22+.5*PACKET_GRAVITY*.22**2,0.,0.)

    def _emit(self,name,tick,poses,clearance):
        self.last_rate[name]=0.
        content=self.contents[name]
        if content.total<=1e-8:
            return
        p,r=poses[name]
        outlet,rate=self._outlet(name,r)
        self.last_rate[name]=rate
        if rate*self.dt<.000001:
            return
        if name in ("spoon","boat"):
            mass=Amount(solid=min(content.solid,rate*self.dt))
        else:
            grams=min(content.water+content.dissolved, rate*self.dt*self.density(name))
            mass=Amount(water=grams*(1-content.concentration),dissolved=grams*content.concentration)
        content.add(mass,-1)
        origin=p+r.apply(outlet)
        direction=r.apply([*outlet[:2],0.])
        direction[2]=0.
        direction/=max(1e-9,np.linalg.norm(direction))
        velocity=.052*direction+np.array([0.,0.,-.024])
        n,flight,landing,gap,margin=self._receiver(origin,velocity,name,poses)
        edge=clearance(origin,landing)
        packet=Parcel(name,mass,tick,origin,velocity,n,flight,landing,gap,margin,edge)
        self.parcels.append(packet)
        self.streams[name]=packet
        key=(name,n)
        entry=self.accumulated_transfers.setdefault(key,{
            "source":name,"receiver":n,"start_tick":tick,"end_tick":tick,"g":0.,"water_g":0.,
            "NaCl_g":0.,"volume_ml":0.,"count":0,"min_gap_m":None,"max_gap_m":None,
            "min_radial_margin_m":None,"min_finger_stream_m":None,"max_spout_error_m":0.,
            "example":[]})
        entry["end_tick"]=tick
        entry["count"]+=1
        entry["max_spout_error_m"]=max(entry["max_spout_error_m"],float(np.linalg.norm(outlet-np.array(OUTLETS[name]))))
        if n is not None:
            for field,value,agg in (("min_gap_m",gap,min),("max_gap_m",gap,max),
                                    ("min_radial_margin_m",margin,min),("min_finger_stream_m",edge,min)):
                entry[field]=float(value if entry[field] is None else agg(entry[field],value))
        if entry["count"]==1 or entry["count"]%36==0:
            entry["example"].append({"tick":tick,"source_origin_m":p.tolist(),"source_xyzw":r.as_quat().tolist(),
                                     "origin_m":origin.tolist(),"landing_m":landing.tolist(),
                                     "receiver_pose":[poses[n][0].tolist(),poses[n][1].as_quat().tolist()] if n else None,
                                     "flight_s":flight,"gap_m":gap,"g":mass.total,
                                     "finger_clearance_m":edge})

    def _arrivals(self,tick):
        remaining=[]
        for packet in self.parcels:
            if (tick-packet.start)*self.dt<packet.arrival:
                remaining.append(packet)
                continue
            n=packet.receiver
            mass=packet.amount
            entry=self.accumulated_transfers[packet.name,n]
            entry["g"]+=mass.total
            entry["water_g"]+=mass.water
            entry["NaCl_g"]+=mass.dissolved+mass.solid
            liquid=mass.water+mass.dissolved
            if liquid:
                water=self.cfg["water_density_g_ml"]
                density=water+(self.cfg["stock_density_g_ml"]-water)*(mass.concentration/.06)
                entry["volume_ml"]+=liquid/density
            entry["last_arrival_tick"]=tick
            if n is None:
                self.spilled.add(mass)
            else:
                self.contents[n].add(mass)
        self.parcels=remaining

    def _stir(self,tick,poses):
        p,r=poses["rod"]
        tip=p+r.apply([.099,0,.003])
        for name in self.exposure:
            v=VESSELS[name]
            q,u=poses[name]
            local=u.inv().apply(tip-q)
            filled=v.floor_z+self.volume(name)/(1e6*math.pi*v.inner_radius*v.inner_radius)
            xy=np.linalg.norm(local[:2])
            stirring=(self.contents[name].water>10 and v.floor_z+.001<local[2]<filled-.001
                      and .006<xy<v.inner_radius-.004 and r.apply([1.,0.,0.])[2]<-.90)
            self.immersed[name]=bool(stirring)
            if stirring:
                self.stir_started.setdefault(name,tick)
                prev=self.last_tip.get(name)
                if prev is not None:
                    ds=float(np.linalg.norm(tip-prev))
                    self.exposure[name]+=ds
                    if name=="stock":
                        amount=self.contents[name]
                        moved=min(amount.solid,self.cfg["salt_target_g"]*1.04*ds/self.recipe[name])
                        amount.solid-=moved
                        amount.dissolved+=moved
                    if self.exposure[name]>=self.recipe[name]:
                        self.finished_mix.setdefault(name,tick)
                self.last_tip[name]=tip
            else:
                self.last_tip.pop(name,None)

    def step(self,tick,poses,clearance):
        self.tick=tick
        self.streams={}
        self._arrivals(tick)
        self.stock.scoop(tick,poses,self.contents)
        for name in OUTLETS:
            self._emit(name,tick,poses,clearance)
        self._stir(tick,poses)

    def salt_stock_state(self,poses):
        return self.stock.state(poses,self.contents["salt_stock"].solid,self.contents["spoon"].solid)

    def observe(self):
        return {
            "salt_stock":dict(self.stock.last_state),
            "contents_g":{n:a.row() for n,a in self.contents.items()},
            "spilled_g":self.spilled.row(),
            "stir_distance_m":dict(self.exposure),
            "immersed":dict(self.immersed),
            "stir_first_tick":dict(self.stir_started),
            "mixed_tick":dict(self.finished_mix),
            "inflight_g":sum(p.amount.total for p in self.parcels),
        }
