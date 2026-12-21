"""A gravity-driven loose-grain model coupled to the real dry-cup poses."""

from dataclasses import dataclass
import math

import numpy as np

from .scene import DRY_CUP, SAMPLES

UP = np.array([0., 0., 1.])
GRAVITY = -9.81*UP


@dataclass
class Grain:
    source: str
    index: int
    mass_g: float
    radius: float
    p: np.ndarray
    v: np.ndarray
    receiver: str | None = None
    clearance: dict | None = None
    aperture_margin: float | None = None


class DryTransfer:
    """Track every grain through a supported slide, free fall, and settled bed."""

    def __init__(self,cfg,meta,geometry):
        self.cfg, self.meta, self.geometry = cfg["process"],meta,geometry
        self.dt = 1/cfg["physics_hz"]
        self.rim = np.array(meta["cup_profile"]["spout_local_m"])
        self.flows = {}
        self.air = []
        self.events = []
        self.received = {n:dict.fromkeys(SAMPLES,0.) for n in SAMPLES}
        self.captured = {n:[] for n in SAMPLES}
        self.spilled = {n:[] for n in SAMPLES}
        self.max_bed = dict.fromkeys(SAMPLES, 0.)
        self.lip_history = {}
        for n,spec in meta["dry_solids"].items():
            centers = np.asarray(spec["centers_local_m"])
            radii = np.asarray(spec["radii_m"])
            # The first leg settles against the downhill inner cup wall.
            # The second follows that wall toward the open lip.
            lateral = centers[:,1]*.28
            wall_x = -np.sqrt((meta["cup_profile"]["radius_m"]-radii-.00030)**2-lateral**2)
            foot = np.column_stack((wall_x,lateral,radii+meta["cup_profile"]["floor_m"]))
            exit_points = np.tile(self.rim,(len(centers),1))
            exit_points[:,1] = lateral
            points = np.stack((centers,foot,exit_points),axis=1)
            displacements = np.diff(points,axis=1)
            length = np.linalg.norm(displacements,axis=2)
            self.flows[n] = {
                "p":centers.copy(), "points":points, "radii":radii,
                "offsets":np.asarray(spec["vertex_offsets_local_m"]),
                "mass":spec["grams"]*radii**3/np.sum(radii**3),
                "directions":displacements/length[...,None],"length":length,
                "leg":np.zeros(len(radii),dtype=np.int8),
                "progress":np.zeros(len(radii)), "speed":np.zeros(len(radii)),
                "cap":self.cfg["dry_slide_speed_m_s"]*(.55+.45*radii/radii.max()),
                "stamp":0,
            }

    def volume_g(self,n):
        return sum(self.received[n].values())

    def remaining_g(self,n):
        f = self.flows[n]
        return float(np.sum(f["mass"][f["leg"] < 2]))

    def spilled_g(self,n):
        return sum(p.mass_g for p in self.spilled[n])

    def pourable(self,rotation):
        up = rotation.inv().apply(UP)
        wall = self.rim-np.array([-.0139,0.,.0031])
        slope = -float(up@wall)/np.linalg.norm(wall)
        return bool(up[0] > .70 and abs(up[1]) < .39 and slope > .25)

    def aim_velocity(self,rotation):
        rail = self.rim-np.array([-.0139,0.,.0031])
        return rotation.apply(rail/np.linalg.norm(rail))*self.cfg["dry_slide_speed_m_s"]*.84

    def guess_bed_top(self,n):
        return self.max_bed[n]

    def _slide(self,n,step,p,rotation):
        f = self.flows[n]
        active = np.flatnonzero(f["leg"] < 2)
        if not len(active):
            return
        up = rotation.inv().apply(UP)
        if up[2] > .86 or up[0] < .22:
            return
        leg = f["leg"][active]
        directions = f["directions"][active,leg]
        slope = -directions@up
        resistance = self.cfg["dry_slide_friction"]*np.sqrt(np.maximum(0.,1.-slope*slope))
        speed = np.clip(f["speed"][active]+self.dt*9.81*(slope-resistance),0.,f["cap"][active])
        # Flow leaves only through the low and outward-facing portion of the rim.
        blocked = (leg == 1) & ((up[0] < .70) | (abs(up[1]) > .39))
        speed[blocked] = 0.
        f["speed"][active] = speed
        start = f["progress"][active]
        length = f["length"][active,leg]
        traveled = np.minimum(length,start+self.dt*speed)
        if np.any(traveled > start):
            f["stamp"] += 1
        f["p"][active] = f["points"][active,leg]+directions*traveled[:,None]
        f["progress"][active] = traveled
        finish = active[traveled >= length-1.e-10]
        if not len(finish):
            return
        releasing = finish[f["leg"][finish] == 1]
        f["leg"][finish] += 1
        f["progress"][finish] = 0.
        f["speed"][finish] = 0.
        if not len(releasing):
            return
        radial = rotation.apply([-1.,0.,0.])
        side,fixed,mobile = self.geometry.spout(step,radial,rotation.apply(UP))
        for i in releasing:
            grain = Grain(n,int(i),float(f["mass"][i]),float(f["radii"][i]),
                          p+rotation.apply(f["p"][i]),
                          rotation.apply(f["directions"][i,1])*float(f["cap"][i]))
            self.air.append(grain)
            self.events.append({"event":"dry_release","source":n,"grain":int(i),"step":step,
                                "g":grain.mass_g,"radius_m":grain.radius,"point_m":grain.p.tolist(),
                                "v_m_s":grain.v.tolist(),"side_deg":side,
                                "spout_axis":radial.tolist(),"cup_up":rotation.apply(UP).tolist(),
                                "fixed_tip_m":fixed,"moving_tip_m":mobile})

    def _miss(self,grain,step,reason):
        if not self.spilled[grain.source]:
            print(f"P098 first dry spill {grain.source}: {reason} step {step}",flush=True)
        self.spilled[grain.source].append(grain)
        self.events.append({"event":"dry_spill","source":grain.source,"grain":grain.index,
                            "step":step,"g":grain.mass_g,"reason":reason,
                            "position_m":grain.p.tolist(),"clearance":grain.clearance})

    def advance(self,step,cups,tubes):
        for n,key in DRY_CUP.items():
            self._slide(n,step,*cups[key])
        if not self.air:
            return
        frames = {n:(p,r,r.inv()) for n,(p,r) in tubes.items()}
        deck = self.meta["table_origin_m"][2]
        pending = []
        for grain in self.air:
            start = grain.p
            grain.p = start+self.dt*grain.v+.5*self.dt**2*GRAVITY
            grain.v += self.dt*GRAVITY
            if grain.receiver is None:
                bound = self.geometry.clearance(step,start,grain.p,grain.radius)
                if grain.clearance is None or bound["clearance_m"] < grain.clearance["clearance_m"]:
                    grain.clearance = bound
                if bound["clearance_m"] <= 0.:
                    self._miss(grain,step,"robot_path")
                    continue
                struck = False
                for n,(p,_,inverse) in frames.items():
                    a,b = inverse.apply([start-p,grain.p-p])
                    spec = self.meta["tube_profiles"][n]
                    rim = spec["rim_z_m"]
                    if a[2] >= rim > b[2]:
                        entry = a+(b-a)*(a[2]-rim)/(a[2]-b[2])
                        radius = float(np.linalg.norm(entry[:2]))
                        margin = spec["inner_radius_m"]-radius-grain.radius
                        if margin >= 0.:
                            grain.receiver = n
                            grain.aperture_margin = margin
                            self.events.append({"event":"dry_mouth","source":grain.source,"receiver":n,
                                                "grain":grain.index,"step":step,"g":grain.mass_g,
                                                "local_m":entry.tolist(),"rim_margin_m":margin,
                                                "rim_radius_m":spec["inner_radius_m"]})
                            break
                        if radius < .009+grain.radius:
                            self._miss(grain,step,"tube_rim")
                            struck = True
                            break
                if struck:
                    continue
            if grain.receiver is not None:
                n = grain.receiver
                p,r,inverse = frames[n]
                location = inverse.apply(grain.p-p)
                spec = self.meta["tube_profiles"][n]
                radius = spec["inner_radius_m"]
                dxy = np.linalg.norm(location[:2])
                if dxy > radius-grain.radius:
                    location[:2] *= (radius-grain.radius)/dxy
                    grain.p = p+r.apply(location)
                    dxy = radius-grain.radius
                # A packed-bed height accounts for the grains already resting
                # in the rounded well. Collision with the glass stays inside.
                bowl = spec["inner_bottom_z_m"] + radius - math.sqrt(radius**2-dxy**2)
                packing = min(.0034,self.volume_g(n)*.018)
                support = bowl+packing+grain.radius
                if location[2] <= support:
                    location[2] = support
                    grain.p = location
                    self.captured[n].append(grain)
                    self.received[n][grain.source] += grain.mass_g
                    self.max_bed[n] = max(self.max_bed[n],support+grain.radius)
                    self.events.append({"event":"dry_settle","source":grain.source,"receiver":n,
                                        "grain":grain.index,"step":step,"g":grain.mass_g,
                                        "local_m":location.tolist(),"clearance":grain.clearance})
                    self.flows[grain.source]["stamp"] += 1
                    continue
            if grain.p[2] <= deck:
                self._miss(grain,step,"bench")
                continue
            pending.append(grain)
        self.air = pending
