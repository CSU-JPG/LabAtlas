"""Pump controls and a volume-conserving model for the primed outlet."""
import math
from dataclasses import dataclass

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

from .motion import NORMAL
from .scene import CUPS, OUTLET_BORE_M, PUMP
from .usd_tools import material

BUTTON = PUMP + "/StartButton"
ENCODER = PUMP + "/SpeedEncoder"
ROTOR = PUMP + "/Rotor"
RECEIVING_Z = .25
INLET_THROAT_Z = .244
BORE = .0132
FLOOR = .012
AREA = math.pi * BORE**2
GRAVITY = 9.81
MIN_EMISSION_RPM = .1


@dataclass
class Parcel:
    exit_s: float
    volume_ml: float
    exit_speed: float
    interval_s: float
    drop: bool = False
    receiver: int | None = None

    def distance(self, t):
        age = max(0., t - self.exit_s)
        return self.exit_speed * age + .5 * GRAVITY * age**2


class Pump:
    def __init__(self, stage, cfg, start):
        self.cfg = cfg["process"]
        origin = np.array(cfg["environment"]["workspace_origin_m"])
        self.table_z = origin[2]
        self.outlet = origin + cfg["layout"]["outlet_m"]
        self.volumes = np.zeros(2)
        self.impact = np.zeros(2)
        self.source = float(cfg["layout"]["initial_ml"])
        self.spill = 0.
        self.t = 0.
        self.end = None
        self.rpm = float(self.cfg["initial_rpm"])
        self.runs = []
        self.encoder_origin = start[ENCODER][1]
        self.last_angle = self.encoder_travel = 0.
        self.button_origin = start[BUTTON][0]
        self.button_down = False
        self.key_held_s = 0.
        self.motor = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(ROTOR + "Joint"), "angular")
        self.actual_rpm = self.target_rpm = 0.
        self.rotor_phase = 0.
        self.tip_ml = 0.
        self.tip_released = False
        self.airborne = []

    def accepting(self, body):
        pos, rotation, _ = body
        center = pos + RECEIVING_Z * rotation[:, 2]
        return (np.linalg.norm(center[:2] - self.outlet[:2]) <= self.cfg["mouth_center_tolerance_m"]
                and .011 < self.outlet[2] - center[2] < .047 and rotation[2, 2] > .996
                and abs(pos[2] - self.table_z) < .004)

    def controls(self, dt, states, contacts):
        encoder = states[ENCODER][1] @ self.encoder_origin.T
        skew = np.array([encoder[2, 1]-encoder[1, 2], encoder[0, 2]-encoder[2, 0],
                         encoder[1, 0]-encoder[0, 1]]) * .5
        angle = math.atan2(skew @ NORMAL, (np.trace(encoder)-1)*.5)
        delta = (angle-self.last_angle+math.pi) % math.tau - math.pi
        self.last_angle = angle
        if self.end is None and contacts.force("/Hand/", ENCODER) > .045:
            initial = self.cfg["initial_rpm"]
            gain = self.cfg["encoder_rpm_per_rad"]
            minimum_travel = (.1 - initial) / gain
            maximum_travel = (350. - initial) / gain
            self.encoder_travel = min(max(self.encoder_travel + delta, minimum_travel), maximum_travel)
            self.rpm = float(round(initial + self.encoder_travel * gain, 1))

        depth = float((self.button_origin - states[BUTTON][0]) @ NORMAL)
        force = contacts.force("/Hand/", BUTTON)
        # Button travel can rebound while the fingertip is still in contact.
        if depth < .00021 and force < .025:
            if self.button_down and self.runs and self.runs[-1]["key_released_s"] is None:
                self.runs[-1]["key_released_s"] = self.t
            self.button_down = False
        if depth > .00066 and force > .06:
            self.key_held_s += dt
        else:
            self.key_held_s = 0.
        if not self.button_down and self.key_held_s >= self.cfg["button_debounce_s"]:
            self.button_down = True
            if self.end is None and not self.airborne and self.actual_rpm <= MIN_EMISSION_RPM:
                self.runs.append({
                    "start_s": self.t, "stop_s": None, "setpoint_rpm": self.rpm,
                    "key_depth_m": depth, "key_force_n": force, "key_released_s": None,
                    "first_rotor_s": None, "first_exit_s": None,
                    "first_arrival_s": None, "last_arrival_s": None,
                    "collection_s": [0., 0.], "volume_ml": [0., 0.],
                })
                self.tip_released = False
                self.end = self.t + self.cfg["duration_s"]
            elif self.end is not None and self.t - self.runs[-1]["start_s"] > .3:
                self.end = self.t
        return depth

    def update(self, dt, states, contacts):
        self.t += dt
        depth = self.controls(dt, states, contacts)
        self.actual_rpm = abs(float(states[ROTOR][2][1])) * 60 / math.tau
        if not self.runs:
            return depth
        run = self.runs[-1]
        target = 0.
        if self.end is not None:
            elapsed = self.t - run["start_s"]
            interval = max(0., min(dt, elapsed, self.end - (self.t - dt)))
            for i, path in enumerate(CUPS):
                if self.accepting(states[path]):
                    run["collection_s"][i] += interval
            if self.t >= self.end - dt * .1:
                run["stop_s"] = self.t
                self.end = None
            else:
                ramp = min(1., elapsed / self.cfg["motor_ramp_s"])
                target = self.rpm * ramp**2 * (3. - 2. * ramp)
        if target != self.target_rpm:
            self.motor.GetTargetVelocityAttr().Set(-target * 6.)
            self.target_rpm = target
        if self.actual_rpm > MIN_EMISSION_RPM and (self.end is not None or self.tip_released):
            if run["first_rotor_s"] is None:
                run["first_rotor_s"] = self.t
            self.emit(dt, run)
        self.land(dt, run, states)
        return depth

    def emit(self, dt, run):
        phase = self.rotor_phase
        travel = self.actual_rpm / 60. * math.tau * dt
        self.rotor_phase = (phase + travel) % math.tau
        rollers = 4
        # Integrate roller pulsations so volume per revolution stays at the nominal value.
        pulse = .24 / rollers * (math.sin(rollers*(phase+travel)) - math.sin(rollers*phase))
        amount = min(self.source, self.cfg["ml_per_rev"] * (travel + pulse) / math.tau)
        if amount <= 0.:
            return
        self.source -= amount
        exit_speed = amount * 1e-6 / (dt * math.pi * OUTLET_BORE_M**2)
        drop = not self.tip_released
        if drop:
            self.tip_ml += amount
            if self.tip_ml < self.cfg["tip_release_ml"]:
                return
            amount, self.tip_ml = self.tip_ml, 0.
            self.tip_released = True
            run["first_exit_s"] = self.t
        self.airborne.append(Parcel(self.t, amount, exit_speed, dt, drop))

    def inlet_height(self, body):
        """World height where the outlet's vertical jet crosses the cylinder bore."""
        pos, rotation, _ = body
        axis = rotation[:, 2]
        if axis[2] <= 0:
            return None
        lateral = self.outlet[:2] - pos[:2]
        # The mouth flares above this section. Require clearance through its throat.
        rise = (INLET_THROAT_Z - lateral @ axis[:2]) / axis[2]
        radial = np.r_[lateral, rise] - INLET_THROAT_Z * axis
        if np.linalg.norm(radial) + OUTLET_BORE_M < BORE:
            return pos[2] + rise
        return None

    def land(self, dt, run, states):
        self.impact *= math.exp(-dt / .13)
        if not self.airborne:
            return
        receivers = [states[path] for path in CUPS]
        inlets = [self.inlet_height(body) for body in receivers]
        waiting = []
        for parcel in self.airborne:
            z = self.outlet[2] - parcel.distance(self.t)
            old_z = self.outlet[2] - parcel.distance(self.t - dt)
            if parcel.receiver is None:
                for i, inlet in enumerate(inlets):
                    if inlet is not None and old_z >= inlet >= z:
                        parcel.receiver = i
                        break
            i = parcel.receiver
            if i is not None and inlets[i] is not None:
                pos, rotation, _ = receivers[i]
                impact_z = pos[2] + (FLOOR + self.volumes[i] * 1e-6 / AREA) * rotation[2, 2]
                if z <= impact_z:
                    self.volumes[i] += parcel.volume_ml
                    self.impact[i] += parcel.volume_ml / .13
                    run["volume_ml"][i] += parcel.volume_ml
                    if run["first_arrival_s"] is None:
                        run["first_arrival_s"] = self.t
                    run["last_arrival_s"] = self.t
                    continue
            if z <= self.table_z:
                self.spill += parcel.volume_ml
            else:
                waiting.append(parcel)
        self.airborne = waiting


class Liquids:
    SIDES = 16
    JET_RINGS = 15
    SURFACE_RADII = (1., .82, .63, .45, .27, .09)
    CIRCLE = tuple((math.cos(i*math.tau/64), math.sin(i*math.tau/64)) for i in range(64))

    def __init__(self, stage, cfg):
        self.reservoir = UsdGeom.Cylinder.Get(stage, "/World/Plumbing/ReservoirLiquid")
        self.reservoir_base = cfg["environment"]["workspace_origin_m"][2] + .005
        self.reservoir_move = UsdGeom.Xformable(self.reservoir).GetOrderedXformOps()[0]
        water = material(stage, "/World/Plumbing/ContentsMaterial", (.025,.35,.70), .046, 1.333)
        jet_water = material(stage, "/World/Plumbing/JetMaterial", (.47,.72,.91), .045, 1.333)
        self.available = [self.mesh(stage, path + "/Contents", len(self.SURFACE_RADII) + 1, 64, water)
                          for path in CUPS]
        self.jet = self.mesh(stage, "/World/Plumbing/FallingStream", self.JET_RINGS, self.SIDES, jet_water)
        self.drop = UsdGeom.Sphere.Define(stage, "/World/Plumbing/DetachingDrop")
        self.drop.CreateRadiusAttr(1.)
        ops = self.drop.GetOrderedXformOps()
        if ops:
            self.drop_move, self.drop_scale = ops
        else:
            self.drop_move = self.drop.AddTranslateOp()
            self.drop_scale = self.drop.AddScaleOp()
        UsdShade.MaterialBindingAPI.Apply(self.drop.GetPrim()).Bind(jet_water)

    @staticmethod
    def mesh(stage, path, rings, sides, mat):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateSubdivisionSchemeAttr("none")
        faces = [tuple(range(sides-1, -1, -1))]
        for ring in range(rings-1):
            a, b = ring*sides, (ring+1)*sides
            faces.extend((a+i, a+(i+1)%sides, b+(i+1)%sides, b+i) for i in range(sides))
        faces.append(tuple(range((rings-1)*sides, rings*sides)))
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        return mesh

    def update(self, volumes, source, pump=None):
        t = 0. if pump is None else pump.t
        for i, (mesh, volume) in enumerate(zip(self.available, volumes, strict=True)):
            if volume <= .002:
                mesh.MakeInvisible()
                continue
            mesh.MakeVisible()
            height = FLOOR + volume*1e-6/AREA
            strength = 0. if pump is None else min(1., pump.impact[i]/1.5)
            rings = [(BORE-.00008, FLOOR)]
            for frac in self.SURFACE_RADII:
                meniscus = .00044 * frac**7
                ripple = strength * .00015 * (1-frac) * math.sin(frac*14 - t*26)
                rings.append(((BORE-.00008)*frac, max(FLOOR+.00001, height+meniscus+ripple)))
            mesh.GetPointsAttr().Set([Gf.Vec3f(r*x, r*y, z) for r,z in rings for x,y in self.CIRCLE])
        h = source*1e-6/(math.pi*.0398**2)
        self.reservoir.GetHeightAttr().Set(h)
        x, y, _ = self.reservoir_move.Get()
        self.reservoir_move.Set(Gf.Vec3d(x, y, self.reservoir_base+h/2))
        self.jet.MakeInvisible()
        self.drop.MakeInvisible()
        if pump is not None:
            self.draw_outlet(pump)

    def draw_outlet(self, pump):
        t = pump.t
        x, y, z = pump.outlet
        bead = next((parcel for parcel in pump.airborne if parcel.drop), None)
        if bead is not None or pump.tip_ml > .002:
            volume = bead.volume_ml if bead is not None else pump.tip_ml
            radius = (volume*3e-6/(4*math.pi))**(1/3)
            distance = max(radius*.65, bead.distance(t)) if bead is not None else radius*.65
            self.drop_move.Set(Gf.Vec3d(x, y, z-distance))
            stretch = 1.19 if bead is not None else 1.07
            self.drop_scale.Set(Gf.Vec3f(radius/stretch**.5, radius/stretch**.5, radius*stretch))
            self.drop.MakeVisible()

        distances, radii = [], []
        for parcel in reversed(pump.airborne):
            if parcel.drop:
                continue
            age = max(0., t-parcel.exit_s)
            velocity = max(.018, parcel.exit_speed + GRAVITY*age)
            distances.append(parcel.distance(t))
            area = parcel.volume_ml * 1e-6 / (parcel.interval_s * velocity)
            radii.append(min(OUTLET_BORE_M, math.sqrt(area/math.pi)))
        if len(distances) < 2:
            return
        attached = distances[0] < .001
        # Sample lower to upper so the closed mesh has outward-facing normals.
        rings = np.linspace(distances[-1], 0. if attached else distances[0], self.JET_RINGS)
        widths = np.interp(rings, distances, radii)
        widths[0] *= .77
        if not attached:
            widths[-1] *= .70
        points = [Gf.Vec3f(x+r*math.cos(a*math.tau/self.SIDES), y+r*math.sin(a*math.tau/self.SIDES), z-d)
                  for d,r in zip(rings, widths, strict=True) for a in range(self.SIDES)]
        self.jet.GetPointsAttr().Set(points)
        self.jet.MakeVisible()
