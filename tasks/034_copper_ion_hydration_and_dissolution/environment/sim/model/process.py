"""Volume-conserving water parcels and a wetting-triggered dissolution model."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .scene import SAMPLES

GRAVITY = np.array([0., 0., -9.81])
UP = np.array([0., 0., 1.])


def free_surface_ml(ml, bottom, radius):
    volume = ml*1.e-6
    bowl = 2/3*math.pi*radius**3
    if volume >= bowl:
        return bottom+radius+(volume-bowl)/(math.pi*radius**2)
    lo, hi = 0., radius
    for _ in range(15):
        z = (lo+hi)/2
        if math.pi*z*z*(radius-z/3) < volume:
            lo = z
        else:
            hi = z
    return bottom+(lo+hi)/2


class TubeCavity:
    """Rounded well and cylindrical tube, in its measured local frame."""

    def __init__(self, profile):
        self.bottom = profile["inner_bottom_z_m"]
        self.radius = profile["inner_radius_m"]
        self.rim = profile["rim_z_m"]
        shoulder = self.bottom + self.radius
        nodes, weights = np.polynomial.legendre.leggauss(64)

        def disks(z0, z1):
            half = (z1-z0)/2
            return (z0+z1)/2 + half*nodes, half*weights

        bowl_z, bowl_weight = disks(self.bottom, shoulder)
        wall_z, wall_weight = disks(shoulder, self.rim)
        self.z = np.concatenate((bowl_z, wall_z))
        bowl_radius = np.sqrt(self.radius**2-(shoulder-bowl_z)**2)
        self.radii = np.concatenate((bowl_radius, np.full_like(wall_z,self.radius)))
        self.disk_volumes_ml = np.concatenate((bowl_weight,wall_weight))*self.radii**2*1.e6
        self.capacity_ml = float(math.pi*self.disk_volumes_ml.sum())

    def surface(self, volume, up):
        """Return retained mL and the local offset of the horizontal surface."""
        if up[2] == 1.:
            retained = min(volume,self.capacity_ml)
            return retained, free_surface_ml(retained,self.bottom,self.radius)
        if up[2] <= 0. or volume <= 0.:
            return 0., 0.

        sideways = np.linalg.norm(up[:2])
        upper = up[2]*self.rim - sideways*self.radius
        lower = up[2]*(self.bottom+self.radius) - self.radius
        if upper <= lower:
            return 0., lower
        centers = up[2]*self.z
        spans = sideways*self.radii

        def below_plane(height):
            chord = np.clip((height-centers)/spans,-1.,1.)
            fractions = np.arcsin(chord) + math.pi/2 + chord*np.sqrt(1.-chord**2)
            return float(fractions @ self.disk_volumes_ml)

        capacity = below_plane(upper)
        if volume >= capacity:
            return capacity, upper
        for _ in range(15):
            height = (lower+upper)/2
            if below_plane(height) < volume:
                lower = height
            else:
                upper = height
        return volume, (lower+upper)/2


@dataclass
class Parcel:
    serial: int
    source: str
    volume: float
    p: np.ndarray
    v: np.ndarray
    tube: str | None = None
    clearance: dict | None = None


class Process:
    def __init__(self, cfg, meta, geometry, dry):
        self.cfg = cfg["process"]
        self.dt = 1/cfg["physics_hz"]
        self.meta = meta
        self.geometry = geometry
        self.dry = dry
        self.samples = {s["id"]:s for s in cfg["workcell"]["samples"]}
        self.target_dissolved = {n:float(sample["soluble"]) for n,sample in self.samples.items()}
        profile = meta["cup_profile"]
        self.lip = np.array(profile["spout_local_m"])
        self.heights = np.linspace(profile["floor_m"], profile["rim_m"], 42)
        self.radius = profile["radius_m"]
        self.stream_radius = self.cfg["stream_radius_m"]
        self.remaining = dict.fromkeys(SAMPLES, self.cfg["water_ml"])
        self.buffer = dict.fromkeys(SAMPLES, 0.)
        self.received = {n:dict.fromkeys(SAMPLES, 0.) for n in SAMPLES}
        self.spilled = dict.fromkeys(SAMPLES, 0.)
        self.wet_at = dict.fromkeys(SAMPLES, None)
        self.colour_at = dict.fromkeys(SAMPLES, None)
        self.dissolved = dict.fromkeys(SAMPLES, 0.)
        self.parcels = []
        self.events = []
        self.serial = 0
        self.lip_history = {}
        self.tube_cavities = {n:TubeCavity(meta["tube_profiles"][n]) for n in SAMPLES}
        self.tube_surfaces = {n:(cavity.bottom,UP) for n,cavity in self.tube_cavities.items()}

    def volume(self, n):
        return sum(self.received[n].values())

    def colour(self, n):
        fraction = self.dissolved[n]
        return tuple(1.+fraction*(channel-1.) for channel in self.samples[n]["rgb"])

    def capacity(self, r):
        local_up = r.inv().apply(UP)
        # Before this threshold a 20 mL cup with ≤8 mL cannot reach its spout.
        if local_up[2] > .848:
            return math.inf
        span = self.radius*np.linalg.norm(local_up[:2])
        threshold = local_up@self.lip
        if span < 1.e-5:
            return 0. if local_up[2] < 0 else math.inf
        x = np.clip((threshold-local_up[2]*self.heights)/span,-1.,1.)
        area = self.radius**2*(np.arcsin(x)+math.pi/2+x*np.sqrt(1.-x*x))
        return float(np.trapezoid(area, self.heights)*1.e6)

    def _release(self, tick, name, p, r, capacity):
        lip = p+r.apply(self.lip)
        history = self.lip_history.setdefault(name, deque(maxlen=self.cfg["nozzle_velocity_window_steps"]))
        history.append((tick,lip.copy()))
        first_step,first_lip = history[0]
        velocity = (lip-first_lip)/(max(1,tick-first_step)*self.dt)
        room = self.remaining[name]
        overflow = max(0., room-capacity)
        flow = min(room, overflow*self.dt/.18, self.dt*self.cfg["max_flow_ml_s"])
        self.remaining[name] -= flow
        self.buffer[name] += flow
        accumulated = self.buffer[name]
        tail = accumulated > .00003 and (overflow < .00010 or room < .0001)
        if accumulated >= self.cfg["parcel_ml"] or tail:
            self.serial += 1
            speed = velocity + [0,0,-.17]
            parcel = Parcel(self.serial,name,accumulated,lip.copy(),speed)
            self.parcels.append(parcel)
            self.buffer[name] = 0.
            outward = r.apply([-1.,0.,0.])
            side, fixed, moving = self.geometry.spout(tick, outward, r.apply(UP))
            self.events.append({
                "event":"release", "id":parcel.serial,"source":name,"step":tick,
                "ml":accumulated,"origin_m":lip.tolist(),"v_m_s":speed.tolist(),
                "spout_axis":outward.tolist(),"cup_up":r.apply(UP).tolist(),
                "fixed_tip_m":fixed, "moving_tip_m":moving, "side_deg":side,
                "cavity_capacity_ml":capacity if math.isfinite(capacity) else None,
            })

    def _crossing(self, parcel, a, b, frames, step):
        for name,(p, r) in frames.items():
            local_a, local_b = r.apply([a-p,b-p])
            profile = self.meta["tube_profiles"][name]
            top, radius = profile["rim_z_m"], profile["inner_radius_m"]
            if local_a[2] >= top > local_b[2]:
                f = (local_a[2]-top)/(local_a[2]-local_b[2])
                xy = local_a[:2]+f*(local_b[:2]-local_a[:2])
                offset = float(np.linalg.norm(xy))
                edge = radius-offset-self.stream_radius
                if edge >= 0.:
                    parcel.tube = name
                    self.events.append({
                        "event":"mouth", "source":parcel.source,"receiver":name,
                        "id":parcel.serial,"step":step,"ml":parcel.volume,
                        "offset_m":offset,"rim_margin_m":edge,"rim_radius_m":radius,
                        "intersection_local_m":[*xy.tolist(),top],
                    })
                    return False
                if offset < .009+self.stream_radius:
                    self._spill(parcel, step, "tube_rim", name)
                    return True
        return False

    def _spill(self, parcel, step, reason, tube=None):
        if self.spilled[parcel.source] == 0.:
            print(f"P098 first spill {parcel.source}: {reason} ({tube}) at step {step}",flush=True)
        self.spilled[parcel.source] += parcel.volume
        self.events.append({
            "event":"spill","id":parcel.serial,"source":parcel.source,"step":step,
            "ml":parcel.volume,"position_m":parcel.p.tolist(),"reason":reason,
            "rim":tube,"stream_witness":parcel.clearance,
        })

    def _tube_surface(self, name, up, step):
        volume = self.volume(name)
        if up[2] > 1. - 5.e-7:
            up = UP
        retained, height = self.tube_cavities[name].surface(volume,up)
        self.tube_surfaces[name] = (height,up)
        if volume-retained <= 1.e-9:
            return
        # Apply the same retained fraction to each contribution to this tube.
        fraction = retained/volume
        losses = {}
        for source, amount in self.received[name].items():
            kept = amount*fraction
            self.received[name][source] = kept
            losses[source] = amount-kept
            self.spilled[source] += losses[source]
        self.events.append({
            "event":"tube_overflow","receiver":name,"step":step,
            "lost_ml":losses,"retained_ml":retained,
        })

    def _arrival(self, parcel, step, local, up):
        n = parcel.tube
        self.received[n][parcel.source] += parcel.volume
        if self.wet_at[n] is None:
            self.wet_at[n] = step
        self.events.append({
            "event":"arrival", "source":parcel.source,"receiver":n,"id":parcel.serial,
            "step":step,"ml":parcel.volume,"local_m":local.tolist(),"stream_witness":parcel.clearance,
        })
        self._tube_surface(n,up,step)

    def advance(self, step, cups, tubes):
        deck = self.meta["table_origin_m"][2]
        for n in SAMPLES:
            p,r = cups[n]
            if self.remaining[n] > 1.e-6 or self.buffer[n] > .00003:
                capacity = self.capacity(r)
                if math.isfinite(capacity) or self.buffer[n] > .00003:
                    self._release(step,n,p,r,capacity)
                else:
                    self.lip_history.pop(n,None)
        frames = {}
        if self.parcels or any(self.volume(n) > 0. for n in SAMPLES):
            frames = {n:(p,r.inv()) for n,(p,r) in tubes.items()}
            for n,(_,inverse) in frames.items():
                self._tube_surface(n,inverse.apply(UP),step)
        active = []
        for parcel in self.parcels:
            a = parcel.p
            b = a + self.dt*parcel.v + .5*self.dt**2*GRAVITY
            parcel.v += self.dt*GRAVITY
            parcel.p = b
            if parcel.tube is None:
                witness = self.geometry.clearance(step,a,b,self.stream_radius)
                if parcel.clearance is None or witness["clearance_m"] < parcel.clearance["clearance_m"]:
                    parcel.clearance = witness
                if witness["clearance_m"] <= 0.:
                    self._spill(parcel,step,"robot_path")
                    continue
                if self._crossing(parcel,a,b,frames,step):
                    continue
            if parcel.tube is not None:
                n = parcel.tube
                position, inverse = frames[n]
                local = inverse.apply(b-position)
                profile = self.meta["tube_profiles"][n]
                if local[2] >= profile["rim_z_m"]:
                    # The tube can move below a parcel still in free flight.
                    # Once clear of the mouth it must meet a receiver again.
                    parcel.tube = None
                else:
                    radius = profile["inner_radius_m"]-.0003
                    rr = float(np.linalg.norm(local[:2]))
                    if rr > radius:
                        # A captured stream can touch the inner wall and drain
                        # down it. The radius projection conserves its inventory.
                        local[:2] *= radius/rr
                        parcel.p = position + inverse.inv().apply(local)
                    bed_top = self.dry.guess_bed_top(n)
                    height,up = self.tube_surfaces[n]
                    on_bed = local[2] <= bed_top*(1-self.dissolved[n])
                    in_water = self.volume(n) > 0. and up @ local <= height
                    if on_bed or in_water:
                        self._arrival(parcel,step,local,up)
                        continue
            if b[2] <= deck:
                self._spill(parcel,step,"bench")
                continue
            active.append(parcel)
        self.parcels = active

        for name in SAMPLES:
            first = self.wet_at[name]
            if first is None or not self.target_dissolved[name] or self.dry.volume_g(name) <= 0.:
                continue
            # Continuous phenomenological wetting, scaled by water availability.
            # Copper tint comes from dissolved material and follows liquid entry.
            availability = min(1., self.volume(name)/1.0)
            progress = self.dissolved[name] + self.dt*availability/self.cfg["dissolve_time_s"]
            self.dissolved[name] = min(1., progress)
            if self.dissolved[name] > .03 and self.colour_at[name] is None:
                self.colour_at[name] = step
                self.events.append({
                    "event":"dissolution", "receiver":name,"step":step,
                    "wet_step":first,"water_ml":self.volume(name),
                    "hue":self.samples[name]["hue"],
                })
