"""Liquid accounting from measured vessel motion, bulb position and gravity."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

GRAVITY = np.array([0., 0., -9.81])
UP = np.array([0., 0., 1.])
CUP_LIP = np.array([-.0217, 0., .0498])
SPECIES = ("silicate", "water", "indicator", "acid")
CUP_NAMES = ("silicate", "water", "mixture")
REAGENTS = ("indicator", "acid", "silicate_trim", "water_trim")
TUBE = "tube"
TINY = 1e-9


def crossing(a, b, level):
    if a[2]>=level>b[2]:
        return a+(b-a)*((level-a[2])/(b[2]-a[2]))
    return None


def tube_fill_height(ml, radius, bottom):
    volume = max(ml,0)*1e-6
    bowl = 2/3*math.pi*radius**3
    if volume>=bowl:
        return bottom+radius+(volume-bowl)/(math.pi*radius**2)
    lo,hi = 0.,radius
    for _ in range(16):
        z = (lo+hi)/2
        if math.pi*z*z*(radius-z/3)<volume:
            lo = z
        else:
            hi = z
    return bottom+(lo+hi)/2


class Vessel:
    def __init__(self, radius, rim, bottom, *, rounded=False, lip=CUP_LIP):
        self.radius,self.rim,self.bottom,self.rounded = radius,rim,bottom,rounded
        self.lip = np.asarray(lip)

    def level(self, ml):
        if self.rounded:
            return tube_fill_height(ml,self.radius,self.bottom)
        return self.bottom+ml*1e-6/(math.pi*self.radius**2)

    def free_plane(self, pose, ml):
        """World-horizontal surface; vessel's low-volume tilted bore remains open."""
        xyz,r = pose
        z = self.level(ml)
        return float((xyz+r.apply([0,0,z]))[2])

    def capacity(self, orientation):
        # Integrate horizontal clipping of the round bore by the measured lip height.
        ux,uy,uz = orientation.inv().apply(UP)
        if uz>0.65:
            return math.inf  # for the validated aliquots the cup is well below the lip
        heights = np.linspace(self.bottom,self.rim,48)
        radial = math.hypot(ux,uy)
        if radial<1e-6:
            return math.inf if uz>0 else 0.
        lip_z = np.dot([ux,uy,uz],self.lip)
        u = np.clip((lip_z-uz*heights)/(radial*self.radius),-1.,1.)
        areas = self.radius**2*(np.arcsin(u)+math.pi/2+u*np.sqrt(1-u*u))
        return float(np.trapezoid(areas,heights)*1e6)


@dataclass
class Parcel:
    id: int
    source: str
    mix: dict
    position: np.ndarray
    velocity: np.ndarray
    radius: float
    born: int
    vessel: str | None = None
    wall: np.ndarray | None = None
    wall_speed: float = 0.

    @property
    def ml(self):
        return sum(self.mix.values())


class Process:
    def __init__(self, cfg, meta, initial):
        self.cfg = cfg["process"]
        self.hz = cfg["physics_hz"]
        self.dt = 1/self.hz
        blank = dict.fromkeys(SPECIES,0.0)
        self.starting = dict(initial)
        self.pourers = tuple(meta["cups"])
        self.cylinders = {n:spec for n,spec in meta["cups"].items() if "graduation_heights_m" in spec}
        self.contents = {n:blank.copy() for n in (*self.pourers,TUBE)}
        for n in CUP_NAMES[:2]:
            self.contents[n][n] = float(initial[n])
        self.buffer = {n:blank.copy() for n in self.pourers}
        self.vessels = {n:Vessel(spec["radius"],spec["rim"],spec["floor"],lip=spec.get("lip_m",CUP_LIP))
                        for n,spec in meta["cups"].items()}
        tube = meta["tube_profile"]
        self.vessels[TUBE] = Vessel(tube["inner_radius_m"],tube["rim_z_m"],
                                    tube["inner_bottom_z_m"],rounded=True)
        self.bottles = meta["bottles"]
        self.liquid = {n:spec.get("liquid",n) for n,spec in self.bottles.items()}
        self.stock = {n:float(initial[n]) for n in self.bottles}
        self.pipette = dict.fromkeys(self.bottles,0.)
        self.squeezed = dict.fromkeys(self.bottles,0.)
        self.raw_squeeze = dict.fromkeys(self.bottles,0.)
        self.meniscus = dict.fromkeys(self.bottles,0.)
        self.tip_positions = {}
        self.parcels = []
        self.events = []
        self.spill_ml = blank.copy()
        self.serial = 0
        self.quiet = dict.fromkeys(self.pourers,0)
        self.previous = None
        self.previous_surfaces = {}
        self.indicator_mixed_ml = 0.
        self.acid_mixed_ml = 0.
        self.red = 0.
        self.gel = 0.
        self.still_s = 0.
        self.mixture_progress = 0.
        self.angular_speed = 0.
        self.raw_spin_rad_s = 0.
        self.tilt_velocity = np.zeros(3)
        self.speed = 0.
        self.settling = False
        self.retained = dict.fromkeys(self.pourers,0.0)

    def ml(self,name):
        return sum(self.contents[name].values())

    def graduation_reading(self, name):
        spec = self.cylinders[name]
        marks = spec["graduation_heights_m"]
        div = spec["divisions_ml"]
        scale = np.arange(5,5+len(marks))*div
        height = self.vessels[name].level(self.ml(name))
        # Interpolate the actual concave surface against the authored ticks.
        value = np.interp(height,[spec["floor"],*marks],[0.,*scale])
        return {"meniscus_bottom_local_m":float(height),"volume_ml":float(value),
                "division_ml":div}

    def bottle_level(self,name):
        spec = self.bottles[name]
        return spec["xyz"][2]+.0032+self.stock[name]*1e-6/(math.pi*.01915**2)

    def _event(self, event, tick, parcel=None, **data):
        if parcel is not None:
            data = dict(id=parcel.id,source=parcel.source,volume_ml=parcel.ml,
                        components_ml=parcel.mix,radius_m=parcel.radius,**data)
        self.events.append({"event":event,"tick":tick,**data})

    def _emit(self, name, mix, pose, velocity, tick, *, is_drop=False):
        self.serial += 1
        radius = (sum(mix.values())*1e-6*3/(4*math.pi))**(1/3) if is_drop else .0012
        p = Parcel(self.serial,name,mix,pose.copy(),velocity.copy(),radius,tick)
        self.parcels.append(p)
        self._event("release",tick,p,world_m=pose.tolist(),velocity_m_s=velocity.tolist(),
                    compression_m=self.squeezed.get(name), angular_speed_rad_s=self.angular_speed)

    def _pour(self, tick, poses):
        for n in self.pourers:
            container, r = poses[n]
            volume = self.ml(n)
            amount = 0.
            if volume>TINY:
                capacity = self.vessels[n].capacity(r)
                self.retained[n] = (min(volume,capacity) if math.isfinite(capacity) else volume)
                amount = min(volume,max(0.,volume-capacity)*self.dt/.16,self.dt*6.5)
                if amount>TINY:
                    for species,ml in self.contents[n].items():
                        share = ml*amount/volume
                        self.contents[n][species] -= share
                        self.buffer[n][species] += share
            buffered = sum(self.buffer[n].values())
            self.quiet[n] = self.quiet[n]+1 if amount<.00012 else 0
            if buffered>=.058 or (buffered>1e-5 and self.quiet[n]>=12):
                mix = {k:ml for k,ml in self.buffer[n].items() if ml>TINY}
                lip = container+r.apply(self.vessels[n].lip)
                self._emit(n,mix,lip,np.array([0.,0.,-.12]),tick)
                self.buffer[n] = dict.fromkeys(SPECIES,0.)

    def _pump(self, name, tick, poses, pressed):
        pos, r = poses[name+"_pipe"]
        left, right = [poses[name+"_bulb"+side][0] for side in ("L","R")]
        compression = float(np.clip(np.dot(left-right,r.apply([1,0,0])),0.,.008))
        prev = self.squeezed[name]
        self.raw_squeeze[name] = compression
        self.squeezed[name] += (1-math.exp(-self.dt/.00765))*(compression-prev)
        displaced = (self.squeezed[name]-prev)*self.cfg["squeeze_displacement_ml_per_m"]
        spec = self.bottles[name]
        tip = pos+r.apply([0,0,spec["tip"]])
        old_tip = self.tip_positions.get(name,tip)
        self.tip_positions[name] = tip
        if not pressed:
            self.meniscus[name] = 0.
            return
        base = np.array(spec["xyz"])
        immersed = (np.linalg.norm(tip[:2]-base[:2])<.015 and
                    base[2]+.0032 < tip[2] < self.bottle_level(name))
        if immersed:
            self.meniscus[name] = 0.
            if displaced<0.:
                sucked = min(-displaced,.76-self.pipette[name],self.stock[name])
                self.stock[name] -= sucked
                self.pipette[name] += sucked
            else:
                returned = min(displaced,self.pipette[name])
                self.pipette[name] -= returned
                self.stock[name] += returned
            return
        self.meniscus[name] = min(self.pipette[name],max(0.,self.meniscus[name]+displaced))
        drop = self.cfg["drop_ml"]
        if self.meniscus[name]>=drop:
            self.meniscus[name] -= drop
            self.pipette[name] -= drop
            velocity = (tip-old_tip)/self.dt-.105*r.apply(UP)
            self._emit(name,{self.liquid[name]:drop},tip,velocity,tick,is_drop=True)

    def _deposit(self, p, name, tick, local, point, a, b, boundary="free_surface", surfaces=None):
        for k,ml in p.mix.items():
            self.contents[name][k] += ml
        self._event("liquid_contact",tick,p,destination=name,local_m=local.tolist(),
                    world_m=point.tolist(),bracket_world_m=[a.tolist(),b.tolist()],
                    surface_z_m=float(point[2]-p.radius),
                    angular_speed_rad_s=self.angular_speed, wall_film=p.wall is not None,
                    first_collection_boundary=boundary,world_surface_bracket_m=surfaces)

    def _spill(self, p, tick, reason):
        for k,ml in p.mix.items():
            self.spill_ml[k] += ml
        self._event("spill",tick,p,reason=reason,world_m=p.position.tolist(),
                    destination=p.vessel)
        return False

    def _inside(self, p, tick, pose, a, b, la, lb):
        name = p.vessel
        v = self.vessels[name]
        pos,r = pose
        target = v.free_plane(pose,self.ml(name))+p.radius
        if p.wall is not None:
            p.wall_speed = max(-.45,p.wall_speed+float(r.inv().apply(GRAVITY)[2])*self.dt)
            p.wall[2] += self.dt*p.wall_speed
            if v.rounded and p.wall[2]<v.bottom+v.radius:
                pad = v.radius-p.radius
                dz = p.wall[2]-v.bottom-v.radius
                radius = math.sqrt(max(0.,pad**2-dz**2))
                p.wall[:2] *= min(1.,radius/max(1e-12,np.linalg.norm(p.wall[:2])))
            b = pos+r.apply(p.wall)
            p.position = b
            lb = p.wall.copy()
        old_target = self.previous_surfaces.get(name,target-p.radius)+p.radius
        start_height,end_height = a[2]-old_target,b[2]-target
        if end_height<=0 and lb[2]<v.rim:
            # Consecutive packets can raise the pool between the two sampled
            # poses. Find the crossing relative to the moving surface, including
            # a parcel swept by a previous packet at the end of the last step.
            fraction = max(0.,start_height)/max(1e-15,max(0.,start_height)-end_height)
            hit = a+(b-a)*fraction
            contact = la+(lb-la)*fraction
            if (v.bottom-.002<contact[2]<v.rim and
                    np.linalg.norm(contact[:2])+p.radius<=v.radius+1e-5 and
                    (not v.rounded or self.ml(name)>=.002)):
                boundary = "free_surface" if start_height>=0 else "immersed_at_step_start"
                self._deposit(p,name,tick,contact,hit,a,b,boundary,
                              [float(old_target-p.radius),float(target-p.radius)])
                return False
        if v.rounded and lb[2]<v.bottom+v.radius and self.ml(name)<.002:
            # In the first dose to an empty rounded tube, the incoming parcel
            # meets the actual hemispherical interior before a pool exists.
            center = np.array([0.,0.,v.bottom+v.radius])
            delta = lb-la
            offset = la-center
            A = delta@delta
            B = 2*(offset@delta)
            pad = v.radius-p.radius
            C = offset@offset-pad**2
            discriminant = B*B-4*A*C
            root = (-B+math.sqrt(discriminant))/(2*A) if A>1e-16 and discriminant>=0 else -1.
            if 0.<=root<=1. and la[2]+root*delta[2]<=center[2]+1e-7:
                local = la+root*delta
                contact = a+root*(b-a)
                self._deposit(p,name,tick,local,contact,a,b,"rounded_glass_bottom")
                return False
            if p.wall is not None and lb[2]<=v.bottom+p.radius:
                self._deposit(p,name,tick,lb,b,a,b,"rounded_glass_bottom")
                return False
        # Wet inner glass can carry the droplet to the liquid under gravity.
        if p.wall is None and lb[2]<v.rim and np.linalg.norm(lb[:2])+p.radius>=v.radius:
            # Solve the inner-wall segment intersection in the moving vessel frame.
            radius = v.radius-p.radius
            delta = lb-la
            A = delta[:2]@delta[:2]
            B = 2*(la[:2]@delta[:2])
            C = la[:2]@la[:2]-radius**2
            discriminant = B*B-4*A*C
            root = (-B+math.sqrt(discriminant))/(2*A) if A>1e-16 and discriminant>=0 else -1.
            if not 0.<=root<=1.:
                return self._spill(p,tick,"escaped_open_vessel")
            contact = la+delta*root
            wall_world = pos+r.apply(contact)
            if v.bottom<contact[2]<v.rim and wall_world[2]>=target:
                p.wall = contact
                p.wall[:2] *= (radius-1e-6)/radius
                p.wall_speed = min(0.,float(r.inv().apply(p.velocity)[2]))
                p.position = pos+r.apply(p.wall)
                self._event("inner_glass_contact",tick,p,destination=name,local_m=contact.tolist())
                return True
            return self._spill(p,tick,"unretained_wall_intersection")
        if lb[2]<v.bottom-.004:
            return self._spill(p,tick,"below_cavity")
        return True

    def _fly(self, p, tick, poses):
        prev = self.previous or poses
        a = p.position.copy()
        if p.wall is None:
            p.position += self.dt*p.velocity+.5*GRAVITY*self.dt**2
            p.velocity += GRAVITY*self.dt
        b = p.position
        for name in ((p.vessel,) if p.vessel else self.vessels):
            if name==p.source:
                continue
            v = self.vessels[name]
            pos,r = poses[name]
            old_pos,old_r = prev[name]
            la = old_r.inv().apply(a-old_pos)
            lb = r.inv().apply(b-pos)
            if not p.vessel:
                hit = crossing(la,lb,v.rim)
                if hit is None:
                    continue
                clearance = v.radius-np.linalg.norm(hit[:2])-p.radius
                if clearance<=0:
                    if clearance>-.004-2*p.radius:
                        return self._spill(p,tick,"rim")
                    continue
                p.vessel = name
                self._event("mouth",tick,p,destination=name,local_m=hit.tolist(),
                            bracket_local_m=[la.tolist(),lb.tolist()],opening_radius_m=v.radius,
                            rim_z_m=v.rim,margin_m=float(clearance),
                            angular_speed_rad_s=self.angular_speed)
            return self._inside(p,tick,poses[name],a,b,la,lb)
        if b[2]<self.bench_z-.001 or tick-p.born>self.hz*3:
            return self._spill(p,tick,"bench_or_expired")
        return True

    def _reaction(self, poses, on_rack):
        c = self.contents[TUBE]
        dt = self.dt
        prev = self.previous or poses
        now,old = poses[TUBE][1],prev[TUBE][1]
        turn = (now*old.inv()).as_rotvec()/dt
        self.raw_spin_rad_s = float(np.linalg.norm(turn))
        axis = now.apply(UP)
        tilt = turn-axis*np.dot(turn,axis)
        self.tilt_velocity += (1-math.exp(-dt/.05))*(tilt-self.tilt_velocity)
        self.angular_speed = float(np.linalg.norm(self.tilt_velocity))
        self.speed = float(np.linalg.norm(poses[TUBE][0]-prev[TUBE][0])/dt)
        mixture = self.contents["mixture"]
        if min(mixture[k] for k in SPECIES[:2])>0:
            self.mixture_progress += (1-self.mixture_progress)*(1-math.exp(-dt/.37))
        elif self.ml("mixture")<TINY:
            self.mixture_progress = 0.
        self.indicator_mixed_ml += (c["indicator"]-self.indicator_mixed_ml)*(
            1-math.exp(-dt/self.cfg["indicator_response_s"]))
        agitation = np.clip(self.angular_speed/.34,0.,1.)
        k = (1-agitation)/self.cfg["acid_passive_mix_s"] + agitation/self.cfg["acid_agitated_mix_s"]
        self.acid_mixed_ml += (c["acid"]-self.acid_mixed_ml)*(1-math.exp(-dt*k))
        equivalent = self.cfg["acid_equivalence_ml_per_ml_stock"]*c["silicate"]
        acid_fraction = self.acid_mixed_ml/equivalent if equivalent>TINY else 0.
        strength = min(1.,self.indicator_mixed_ml/(self.cfg["drop_ml"]*.80))
        self.red = float(strength*np.clip((1.02-acid_fraction)/.46,0.,1.)**1.35) if equivalent>TINY else 0.
        self.acid_fraction = acid_fraction
        self.equivalence_ml = equivalent
        self.settling = (on_rack and self.angular_speed<self.cfg["stationary_limit_rad_s"]
                         and self.speed<self.cfg["stationary_limit_m_s"]
                         and self.red<=self.cfg["endpoint_max_red_fraction"] and
                         acid_fraction>=self.cfg["endpoint_min_acid_fraction"])
        self.still_s = self.still_s+dt if self.settling else 0.
        if self.settling:
            target = min(1.,acid_fraction,c["silicate"]/1.5)
            self.gel += (target-self.gel)*(1-math.exp(-dt/self.cfg["gel_build_s"]))

    def advance(self,tick,poses,on_rack,bench_z,pressed=()):
        self.bench_z = bench_z
        self._reaction(poses,on_rack)
        self._pour(tick,poses)
        for name in self.bottles:
            self._pump(name,tick,poses,name in pressed)
        self.parcels = [p for p in self.parcels if self._fly(p,tick,poses)]
        self.previous_surfaces = {n:v.free_plane(poses[n],self.ml(n))
                                  for n,v in self.vessels.items()}
        self.previous = poses

    def balance(self):
        return {k:sum(c[k] for c in self.contents.values())+
                  sum(c[k] for c in self.buffer.values())+
                  sum(p.mix.get(k,0.) for p in self.parcels)+self.spill_ml[k]+
                  sum(self.stock[n]+self.pipette[n] for n in self.bottles if self.liquid[n]==k)
                  for k in SPECIES}

    def observation(self):
        return {
            "tube_ml":self.contents[TUBE].copy(),"mixture_ml":self.contents["mixture"].copy(),
            "source_ml":{n:self.ml(n) for n in CUP_NAMES[:2]},
            "cylinders_ml":{n:self.contents[n].copy() for n in self.cylinders},
            "cylinder_levels":{n:self.graduation_reading(n) for n in self.cylinders},
            "pending_pour_film_ml":{k:sum(c[k] for c in self.buffer.values()) for k in SPECIES},
            "squeeze_m":self.raw_squeeze.copy(),"stocks_ml":self.stock.copy(),
            "pipette_ml":self.pipette.copy(),"spill_ml":self.spill_ml.copy(),
            "mixture_uniformity":self.mixture_progress,"indicator_mixed_ml":self.indicator_mixed_ml,
            "acid_mixed_ml":self.acid_mixed_ml,"red_fraction":self.red,
            "mixed_equivalence_fraction":self.acid_fraction,"acid_equivalence_ml":self.equivalence_ml,
            "agitation_rad_s":self.angular_speed,"tube_speed_m_s":self.speed,
            "raw_angular_speed_rad_s":self.raw_spin_rad_s,
            "continuous_rack_rest_s":self.still_s,"gel_fraction":self.gel,
        }

