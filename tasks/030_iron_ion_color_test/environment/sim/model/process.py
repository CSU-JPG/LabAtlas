"""Conservative liquid parcels, bulb displacement, and qualitative colour."""

from dataclasses import dataclass
import math

import numpy as np


G = np.array([0.0, 0.0, -9.81])
CUP_LIP = np.array([-.0217, 0, .0498])
CUP_RADIUS = .0155
CUP_FLOOR = .0025
CUP_RIM = .05
KINDS = ("FeCl3", "FeCl2", "KSCN")


def free_surface_ml(ml, bottom, radius):
    """Height in a tube with a hemispherical bottom and cylindrical wall."""
    volume = ml*1e-6
    bowl = 2/3*math.pi*radius**3
    if volume >= bowl:
        return bottom + radius + (volume - bowl) / (math.pi*radius**2)
    lo, hi = 0., radius
    for _ in range(15):
        z = (lo+hi)/2
        if math.pi*z*z*(radius-z/3) < volume:
            lo = z
        else:
            hi = z
    return bottom+(lo+hi)/2


def retained_capacity(rotation, lip):
    """Integrate the circular cavity clipped by a horizontal plane at the spout."""
    ux, uy, uz = rotation.inv().apply([0, 0, 1])
    heights = np.linspace(CUP_FLOOR,CUP_RIM,48)
    across = math.hypot(ux, uy)
    if across < 1e-5:
        return math.pi*CUP_RADIUS**2*(CUP_RIM-CUP_FLOOR)*1e6 if uz > 0 else 0.0
    x = np.clip((np.dot([ux,uy,uz],lip)-uz*heights)/(across*CUP_RADIUS), -1, 1)
    areas = CUP_RADIUS**2*(np.arcsin(x) + math.pi/2 + x*np.sqrt(1-x*x))
    return float(np.trapezoid(areas, heights)*1e6)


def _cross(a, b, z):
    if a[2] >= z > b[2]:
        return a+(b-a)*((z-a[2])/(b[2]-a[2]))
    return None


@dataclass
class Parcel:
    serial: int
    kind: str
    volume: float
    radius: float
    position: np.ndarray
    velocity: np.ndarray
    born: int
    tube: str | None = None
    entered: int | None = None
    inside_stock: bool = False
    wall_xy: np.ndarray | None = None
    wall_speed: float = 0.
    wall_tick: int | None = None
    minimum_robot_clearance: dict | None = None


class LiquidProcess:
    """Hydraulic and chemical approximations use actual rigid-body observations."""

    def __init__(self, cfg, metadata, pour_geometry=None):
        self.pour_geometry = pour_geometry
        self.cfg = cfg["process"]
        self.hz = cfg["physics_hz"]
        self.dt = 1/self.hz
        self.meta = metadata
        self.quantum = float(self.cfg["drop_ml"])
        self.cup = {kind: float(self.cfg["sample_ml"]) for kind in KINDS[:2]}
        self.tubes = {name: dict.fromkeys(KINDS,0.0) for name in KINDS[:2]}
        self.bottle = float(self.cfg["bottle_fill_ml"])
        self.bottle_base = np.array(self.meta["bottle_m"])
        self.bottle_rim = self.bottle_base[2]+self.meta["dropper_seat_z_m"]
        self.stock_returns_ml = 0.0
        self.pipette = 0.0
        self.air_displaced = 0.0
        self.stock_intake_ml = 0.0
        self.squeeze = 0.0
        self.squeeze_raw = 0.0
        self.tip = None
        self.serial = 0
        self.parcels = []
        self.events = []
        self.first_reaction_tick = None
        self.colour_events = []
        self.pour_buffer = dict.fromkeys(KINDS[:2], 0.0)
        self.colours = self.colour_at(0)
        self.last_mouth_clearance_m = math.inf
        self.mouth_clearance_by_tube_m = dict.fromkeys(KINDS[:2],math.inf)

    def bottle_level(self):
        return self.meta["bottle_m"][2] + .0032 + self.bottle * 1e-6/(math.pi*.01915**2)

    def level(self, tube):
        spec = self.meta["tube_profiles"][tube]
        return free_surface_ml(sum(self.tubes[tube].values()), spec["inner_bottom_z_m"],
                               spec["inner_radius_m"])

    def _emit(self, kind, volume, pos, speed, tick, squeeze=0, *, cup_rotation=None):
        # The continuous sample jet is represented by tighter spatial packets.
        radius = (3*volume*1e-6/(4*math.pi))**(1/3) if kind == "KSCN" else .0012
        self.serial += 1
        # A drop forming at a nozzle already in the bottle belongs to the
        # bottle's wet side. A forming meniscus may touch the inner neck.
        # A fully detached drop coming from outside must clear the whole rim.
        stock = kind=="KSCN" and self._inside_bottle(pos,0.)
        self.parcels.append(Parcel(self.serial,kind,volume,radius,pos.copy(),speed.copy(),tick,
                                   inside_stock=stock))
        if kind == "KSCN":
            self.events.append({
                "event":"release", "id":self.serial,"kind":kind,"tick":tick,
                "volume_ml":volume,"position_m":pos.tolist(),"velocity_m_s":speed.tolist(),
                "squeeze_m":squeeze,"inside_stock_at_release":stock,
            })
        elif self.pour_geometry is not None:
            radial = cup_rotation.apply([CUP_LIP[0], CUP_LIP[1], 0.])
            cup_up = cup_rotation.apply([0., 0., 1.])
            self.events.append({
                "event":"release", "id":self.serial,"kind":kind,"tick":tick,
                "volume_ml":volume,"position_m":pos.tolist(),"velocity_m_s":speed.tolist(),
                **self.pour_geometry.spout_direction(tick,radial,cup_up),
            })

    def _pour(self, tick, poses):
        for kind, volume in self.cup.items():
            pos, rotation = poses[kind+"_Cup"]
            if volume > 1e-6:
                overflow = volume-retained_capacity(rotation, CUP_LIP)
                issued = min(volume, max(0.,overflow)*self.dt/.19, self.dt*6.5)
                self.cup[kind] -= issued
                self.pour_buffer[kind] += issued
            buffered = self.pour_buffer[kind]
            if buffered >= .070 or (buffered > .00001 and self.cup[kind] < .00007):
                lip = pos + rotation.apply(CUP_LIP)
                self._emit(kind, buffered, lip, np.array([0.,0.,-.17]), tick, cup_rotation=rotation)
                self.pour_buffer[kind] = 0.0

    def _pump(self, tick, poses):
        pos, rotation = poses["Pipette"]
        left, right = poses["BulbLeft"][0], poses["BulbRight"][0]
        # Their reference origins coincide; right/left skin proxies translate
        # toward each other against the source springs when squeezed.
        x_axis = rotation.apply([1,0,0])
        self.squeeze_raw = float(np.clip(np.dot(left-right,x_axis),0.,.008))
        previous = self.squeeze
        self.squeeze += (self.squeeze_raw-self.squeeze)*.42
        displaced = (self.squeeze-previous) * self.cfg["squeeze_displacement_ml_per_m"]
        tip = pos + rotation.apply([0,0,self.meta["dropper_tip_z_m"]])
        old_tip = tip if self.tip is None else self.tip
        self.tip = tip
        bottle = self.bottle_base
        submerged = (np.linalg.norm(tip[:2]-bottle[:2]) < .015 and
                     bottle[2]+.0032 < tip[2] < self.bottle_level())
        if submerged:
            self.air_displaced = 0.0
            if displaced < 0:
                sucked = min(-displaced,.46-self.pipette,self.bottle)
                self.bottle -= sucked
                self.pipette += sucked
                self.stock_intake_ml += sucked
            else:
                returned = min(displaced,self.pipette)
                self.pipette -= returned
                self.bottle += returned
            return

        # The narrow tip retains liquid until a new positive bulb stroke.
        # Negative displacement retracts any pending meniscus, not a falling drop.
        self.air_displaced = min(self.pipette,max(0.,self.air_displaced+displaced))
        if self.air_displaced+1e-8 >= self.quantum and self.pipette+1e-8 >= self.quantum:
            speed = (tip-old_tip)/self.dt + rotation.apply([0,0,-.14])
            self._emit("KSCN", self.quantum, tip, speed, tick, self.squeeze)
            self.pipette -= self.quantum
            self.air_displaced -= self.quantum

    def _inside_bottle(self, xyz, clearance):
        # Interpolated from the bottle's open glass profile in the reference
        # asset. The neck narrows above the shoulder; the axes are fixed.
        height=xyz[2]-self.bottle_base[2]
        radii_z=(.0032,.006,.055,.060,.064,.067,.080)
        radii=(.016,.0193,.0184,.0140,.0076,.0068,.00745)
        radius=float(np.interp(height,radii_z,radii))
        radial=np.linalg.norm(xyz[:2]-self.bottle_base[:2])
        return bool(.0032<height<self.meta["dropper_seat_z_m"] and radial+clearance<radius)

    def _stock_contact(self, parcel, start, end, tick):
        if not parcel.inside_stock:
            entry=_cross(start,end,self.bottle_rim)
            if entry is None or np.linalg.norm(entry[:2]-self.bottle_base[:2])+parcel.radius>=.00745:
                return False
            parcel.inside_stock=True
        level=self.bottle_level()
        wetted=_cross(start,end,level+parcel.radius)
        if wetted is not None and self._inside_bottle(wetted,parcel.radius):
            self.bottle+=parcel.volume
            self.stock_returns_ml+=parcel.volume
            self.events.append({"event":"stock_return","id":parcel.serial,"kind":"KSCN",
                                "tick":tick,"volume_ml":parcel.volume,"surface_m":level,
                                "world_m":wetted.tolist(),
                                "bracket_world_m":[start.tolist(),end.tolist()]})
            return True
        return False

    def mass_balance(self):
        amount={}
        for k in KINDS:
            transferred=sum(x[k] for x in self.tubes.values())
            in_flight=sum(p.volume for p in self.parcels if p.kind==k)
            stored=(self.bottle+self.pipette if k=="KSCN" else self.cup[k]+self.pour_buffer[k])
            amount[k]=stored+transferred+in_flight+self.spill(k)
        return amount

    def _receive(self, parcel, name, a, b, start, end, tick, level, radius):
        contact = _cross(a,b,level+parcel.radius)
        if contact is None or np.linalg.norm(contact[:2])+parcel.radius >= radius:
            return False
        self.tubes[name][parcel.kind] += parcel.volume
        if (parcel.kind == "KSCN" and self.tubes[name]["FeCl3"] > 0
                and self.first_reaction_tick is None):
            self.first_reaction_tick = tick
        self.events.append({
            **({"minimum_robot_clearance":parcel.minimum_robot_clearance}
               if parcel.minimum_robot_clearance is not None else {}),
            "event":"liquid_contact", "id":parcel.serial,"kind":parcel.kind,"tube":name,
            "tick":tick,"volume_ml":parcel.volume,"radius_m":parcel.radius,
            "entered_tick":parcel.entered,"wall_tick":parcel.wall_tick,"local_m":contact.tolist(),
            "bracket_local_m":[a.tolist(),b.tolist()],
            "bracket_world_m":[start.tolist(),end.tolist()],
            "surface_m":level,"inner_radius_m":radius,
        })
        return True

    def _run_down_wall(self, parcel, poses, tick):
        name = parcel.tube
        origin,rotation = poses[name+"_Tube"]
        # Wall contact damps radial motion. The wetted drop then follows the
        # local wall downward, with a simple viscous limit on axial speed.
        a = rotation.inv().apply(parcel.position-origin)
        a[:2] = parcel.wall_xy
        acceleration = rotation.inv().apply(G)[2]
        parcel.wall_speed = max(-self.cfg["wall_film_max_speed_m_s"],
                                parcel.wall_speed+acceleration*self.dt)
        b = a + np.array([0.,0.,parcel.wall_speed*self.dt])
        start,end = origin+rotation.apply([a,b])
        parcel.position=end
        profile=self.meta["tube_profiles"][name]
        return not self._receive(parcel,name,a,b,start,end,tick,self.level(name),
                                 profile["inner_radius_m"])

    def _touch_wall(self, parcel, pose, a, b, start, end, tick, radius, rim, level):
        origin,rotation = pose
        radial = radius-parcel.radius
        p, delta = a[:2], (b-a)[:2]
        A = float(delta@delta)
        B = 2*float(p@delta)
        C = float(p@p)-radial**2
        if A<1e-16:
            return False
        fraction=(-B+math.sqrt(max(0.,B*B-4*A*C)))/(2*A)
        if not 0<=fraction<=1:
            return False
        hit=a+fraction*(b-a)
        if not level+parcel.radius<hit[2]<rim:
            return False
        parcel.wall_xy=hit[:2]*(radial-1e-6)/radial
        parcel.wall_tick=tick
        hit[:2]=parcel.wall_xy
        parcel.position=origin+rotation.apply(hit)
        parcel.wall_speed=max(-self.cfg["wall_film_max_speed_m_s"],
                              min(0.,rotation.inv().apply(parcel.velocity)[2]))
        self.events.append({"event":"inner_glass_contact","id":parcel.serial,"kind":"KSCN",
                            "tube":parcel.tube,"tick":tick,"local_m":hit.tolist(),
                            "inner_radius_m":radius,"radius_m":parcel.radius,
                            "bracket_local_m":[a.tolist(),b.tolist()],
                            "bracket_world_m":[start.tolist(),end.tolist()]})
        return True

    def _move(self, parcel, poses, tick):
        if parcel.wall_xy is not None:
            return self._run_down_wall(parcel,poses,tick)
        dt = self.dt
        start = parcel.position
        end = start + parcel.velocity*dt + .5*G*dt*dt
        parcel.position = end
        parcel.velocity += G*dt
        if parcel.kind != "KSCN" and self.pour_geometry is not None:
            measured = self.pour_geometry.segment_clearance(tick,start,end,parcel.radius)
            previous = parcel.minimum_robot_clearance
            if previous is None or measured["clearance_m"] < previous["clearance_m"]:
                parcel.minimum_robot_clearance = measured
            if measured["clearance_m"] <= 0.:
                self.events.append({
                    "event":"robot_spill","id":parcel.serial,"kind":parcel.kind,
                    "tick":tick,"volume_ml":parcel.volume,"radius_m":parcel.radius,
                    "minimum_robot_clearance":measured,
                })
                return False
        if parcel.kind=="KSCN" and self._stock_contact(parcel,start,end,tick):
            return False
        for name in (parcel.tube,) if parcel.tube else KINDS[:2]:
            origin, orientation = poses[name+"_Tube"]
            a,b = orientation.inv().apply([start-origin,end-origin])
            spec = self.meta["tube_profiles"][name]
            radius = spec["inner_radius_m"]
            rim = spec["rim_z_m"]
            position = _cross(a,b,rim)
            if parcel.tube is None and position is not None:
                radial = float(np.linalg.norm(position[:2]))
                if radial+parcel.radius < radius:
                    parcel.tube, parcel.entered = name, tick
                    entry = {"event":"mouth", "id":parcel.serial, "kind":parcel.kind,"tube":name,
                             "tick":tick,"volume_ml":parcel.volume,
                             "radius_m":parcel.radius,"local_m":position.tolist(),
                             "bracket_local_m":[a.tolist(),b.tolist()],
                             "bracket_world_m":[start.tolist(),end.tolist()],
                             "opening_m":radius,"rim_m":rim}
                    self.events.append(entry)
                elif radial <= .010+parcel.radius:
                    self.events.append({"event":"rim_spill","id":parcel.serial,"kind":parcel.kind,
                                        "tube":name,"tick":tick,"volume_ml":parcel.volume,
                                        "mouth_radial_m":radial})
                    return False
            if parcel.tube != name:
                continue
            level = self.level(name)
            if self._receive(parcel,name,a,b,start,end,tick,level,radius):
                return False
            if b[2] < rim and np.linalg.norm(b[:2])+parcel.radius >= radius:
                if (parcel.kind=="KSCN" and self._touch_wall(
                        parcel,(origin,orientation),a,b,start,end,tick,radius,rim,level)):
                    return True
                self.events.append({"event":"wall_spill","id":parcel.serial,"kind":parcel.kind,
                                    "tube":name,"tick":tick,"volume_ml":parcel.volume,
                                    "local_m":b.tolist()})
                return False
        if end[2] < self.meta["base_m"][2]-.012:
            self.events.append({"event":"spill","id":parcel.serial,"kind":parcel.kind,"tick":tick,
                                "position_m":end.tolist(),"volume_ml":parcel.volume})
            return False
        return True

    def advance(self, tick, poses):
        self._pour(tick,poses)
        self._pump(tick,poses)
        self.parcels = [p for p in self.parcels if self._move(p,poses,tick)]
        self.colours = self.colour_at(tick)
        for name in KINDS[:2]:
            origin, rotation = poses[name + "_Tube"]
            local_tip = rotation.inv().apply(self.tip-origin)
            if np.linalg.norm(local_tip[:2]) < .012:
                distance = local_tip[2]-self.meta["tube_profiles"][name]["rim_z_m"]
                self.mouth_clearance_by_tube_m[name] = min(self.mouth_clearance_by_tube_m[name],distance)
                self.last_mouth_clearance_m = min(self.last_mouth_clearance_m,distance)

    def colour_at(self, tick):
        """Display a rapid colour front and then the mixed red solution."""
        colours = {}
        for name, amount in self.tubes.items():
            base = np.asarray(self.cfg["baseline_colors"][name])
            other = np.asarray(self.cfg["product_color"])
            if amount["KSCN"] <= 0 or amount["FeCl3"] <= 0 or self.first_reaction_tick is None:
                colours[name] = [base.tolist()]*9
                continue
            age = max(0.,(tick-self.first_reaction_tick)/self.hz)
            front = 1.12*(1-math.exp(-3.7*age/self.cfg["mixing_time_s"]))
            density = min(1., amount["KSCN"]/self.quantum)
            colours[name] = [
                ((1-weight)*base+weight*other).tolist()
                for depth in np.linspace(1,0,9)
                for weight in [density*float(np.clip((front+.10-depth)*8,0,1))]
            ]
        return colours

    def spill(self, kind):
        return sum(e["volume_ml"] for e in self.events
                   if e["kind"]==kind and "spill" in e["event"])
