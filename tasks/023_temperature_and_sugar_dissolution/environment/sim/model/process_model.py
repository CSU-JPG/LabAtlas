"""Gravity-fed sugar transfer and a temperature-dependent visual dissolution model."""

import math
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from . import asset_geometry as eq
from .scene import HZ, material

COUNT = 480


def rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q), -1))


def vectors(values):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(values, dtype=np.float32))


LCD_SYMBOLS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg",
               "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
LCD_OFF = (.30, .37, .31)
LCD_ON = (.009, .016, .010)


def create_timer_display(stage, timer):
    # Keep the front surface in the acceleration structure as the digits
    # change. LCD segments modulate reflectance on the same fixed surface.
    path = timer["root"]+"/Display"
    mesh = UsdGeom.Mesh.Define(stage, path)
    vertices = []
    segments = [(0,.006,.005,.001),(.003,.003,.001,.005),(.003,-.003,.001,.005),
                (0,-.006,.005,.001),(-.003,-.003,.001,.005),(-.003,.003,.001,.005),
                (0,0,.005,.001)]
    rectangles = [(x+dx,.002+dy,w,h) for x in .006+(np.arange(5)-2)*.0084
                  for dx,dy,w,h in segments]
    rectangles += [(x,y,.0009,.0009) for y in (0.,.004) for x in (-.0066,.0102)]
    for x,y,w,h in rectangles:
        vertices.extend((x+sx*w/2,y+sy*h/2,.01383) for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1)))
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([4]*len(rectangles))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(vertices))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set([LCD_OFF]*len(rectangles))
    face = material(stage, timer["root"]+"/LCDInk", LCD_OFF, .42)
    shader = UsdShade.Shader.Get(stage, str(face.GetPath())+"/Surface")
    colors = UsdShade.Shader.Define(stage, str(face.GetPath())+"/SegmentReflectance")
    colors.CreateIdAttr("UsdPrimvarReader_float3")
    colors.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    colors.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.GetInput("diffuseColor").ConnectToSource(colors.ConnectableAPI(),"result")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(face)
    timer["display"] = path


def create_visuals(stage, meta):
    sugar = material(stage, "/World/Experiment/SugarCrystal", (.96, .95, .93), .46)
    for group in eq.GROUPS:
        path = meta["objects"][group+"_dose"]["root"].rsplit("/",1)[0]+"/Sugar_"+group
        points = UsdGeom.PointInstancer.Define(stage, path)
        prototype = UsdGeom.Cube.Define(stage, path+"/Crystal")
        prototype.CreateSizeAttr(.001)
        UsdShade.MaterialBindingAPI.Apply(prototype.GetPrim()).Bind(sugar)
        points.CreatePrototypesRel().SetTargets([prototype.GetPath()])
        meta["objects"][group+"_dose"]["crystals"] = path
        create_timer_display(stage, meta["timers"][group])


class Group:
    def __init__(self, mass, seed, timer_repeat_s):
        rng = np.random.default_rng(seed)
        self.initial = np.column_stack([rng.normal(0,.0035,COUNT).clip(-.008,.008),
                                       rng.normal(.007,.005,COUNT).clip(-.006,.018),
                                       rng.uniform(.0023,.0051,COUNT)])
        self.position = np.zeros((COUNT,3))
        self.velocity = np.zeros((COUNT,3))
        self.mass = mass
        self.status = np.zeros(COUNT, dtype=np.int8)
        self.arrival = np.full(COUNT, -1.)
        self.edge = (mass*1e-3/(1587*COUNT))**(1/3)
        orientations = Rotation.random(COUNT, random_state=rng)
        self.orient = orientations.as_quat()
        self.vertical_spans = np.abs(orientations.as_matrix()[:, 2, :]).sum(axis=1)
        self.release_credit = 0.0
        self.start = None
        self.observation = None
        self.timer_edges = []
        self.button_down = False
        self.setting_edges = []
        self.setting_key_down = False
        self.next_repeat = None
        self.timer_repeat_steps = round(timer_repeat_s * HZ)
        self.preset_seconds = 0
        self.setting_changes = []
        self.max_travel = 0.0
        self.end_max_tilt_deg = 0.
        self.release_geometry = None
        self.lip_positions = deque(maxlen=5)
        self.release_complete_time = None
        self.last_display = None

    def increment_seconds_setting(self, step):
        self.preset_seconds = (self.preset_seconds + 1) % 60
        self.setting_changes.append({"time_s": step / HZ, "seconds": self.preset_seconds})

    def update_timer(self, step, start_travel, seconds_travel):
        if self.setting_key_down:
            self.setting_key_down = seconds_travel > eq.TIMER_RELEASE
            if self.setting_key_down and not self.timer_edges and step >= self.next_repeat:
                self.increment_seconds_setting(step)
                self.next_repeat = step + self.timer_repeat_steps
        elif seconds_travel >= eq.TIMER_TRIP:
            self.setting_key_down = True
            self.setting_edges.append(step)
            if not self.timer_edges:
                self.increment_seconds_setting(step)
            # The manufacturer specifies rapid advance on hold. The switch
            # repeat cadence here is an estimate at the 240 Hz control rate.
            self.next_repeat = step + self.timer_repeat_steps

        self.max_travel = max(self.max_travel, start_travel)
        if self.button_down:
            self.button_down = start_travel > eq.TIMER_RELEASE
        elif start_travel >= eq.TIMER_TRIP:
            self.button_down = True
            self.timer_edges.append(step)

    def timer_elapsed_steps(self, step):
        if not self.timer_edges:
            return 0
        end = self.timer_edges[1] if len(self.timer_edges) >= 2 else step
        return min(end-self.timer_edges[0], self.preset_seconds*HZ)

    def timer_display_seconds(self, step):
        left = self.preset_seconds*HZ-self.timer_elapsed_steps(step)
        return (left+HZ-1)//HZ

    def masses(self, t, decay):
        water = self.arrival >= 0
        age = np.maximum(0., t-self.arrival)
        fraction = np.maximum(0., 1.-decay*age)
        return float(self.mass*np.sum(fraction[water]**3)/COUNT), fraction


class ProcessModel:
    def __init__(self, runtime):
        self.runtime = runtime
        self.meta = runtime.meta
        self.exp = runtime.meta["experiment"]
        self.groups = {g: Group(self.exp["dose_mass_g"], self.meta["configuration"]["selection"]["randomization"]["seed"],
                                self.exp.get("timer_setting_repeat_s", .45))
                       for g in eq.GROUPS}
        self.states = runtime.object_states()
        self.bath_meshes = {}
        self.ripple_events = {label: [] for label in eq.GROUPS}
        for label in eq.GROUPS:
            info = self.meta["objects"][label+"_beaker"]
            mesh = UsdGeom.Mesh.Get(runtime.stage, info["bath_water_path"])
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float).reshape(eq.BATH_SURFACE_BANDS+5, -1, 3)
            center = np.asarray(info["rack_position_m"][:2])
            directions = points[1,:,:2]-center
            directions /= np.linalg.norm(directions, axis=1)[:,None]
            self.bath_meshes[label] = (mesh, points, center, directions, float(points[1,0,2]))

    def sync_bath(self, label, cup):
        mesh, points, rack_xy, directions, surface = self.bath_meshes[label]
        base = np.asarray(cup["position_m"])
        axis = rotation(cup["quaternion_wxyz"]).apply([0.,0.,1.])
        lowest = base[2] - eq.BEAKER_FOOT_RADIUS * np.linalg.norm(axis[:2])
        depth = surface - lowest
        active = np.clip((depth+.0015)/.0025, 0., 1.)
        if np.linalg.norm(base[:2]-rack_xy) > .04:
            active = 0.
        active = active*active*(3.-2.*active)
        section_height = max(0., (surface-base[2])/max(.5, axis[2]))
        shoulder_height = min(.002, section_height)
        # The authored base widens from the glass foot to the cylindrical wall
        # within 2 mm. Keep the rest of the recess cylindrical.
        heights = np.array([section_height, shoulder_height, 0.])
        radii = np.interp(heights, [0., .0003, .001, .002],
                          [eq.BEAKER_FOOT_RADIUS, .016, .0168, .017])+.00012
        centers = base[:2]+heights[:,None]*axis[:2]
        outer_sections = centers[:,None,:]+radii[:,None,None]*directions
        empty_sections = rack_xy+.00015*directions
        cross_sections = empty_sections+active*(outer_sections-empty_sections)
        empty_levels = np.array([surface, surface-.00012, surface-.00025])
        shoulder = min(empty_levels[1], base[2]+shoulder_height*axis[2]-.00012)
        bottom = min(shoulder-.00013, lowest-.0003)
        levels = empty_levels+active*(np.array([surface, shoulder, bottom])-empty_levels)
        radial = np.linspace(0., 1., eq.BATH_SURFACE_BANDS+2)[:,None,None]
        top = np.empty_like(points[1:-2])
        top[:,:,:2] = points[0,:,:2]+radial*(cross_sections[0]-points[0,:,:2])
        top[:,:,2] = surface
        now = self.runtime.steps/HZ
        time_to_fade = 2.2
        for emitted, origin, radius, amplitude in self.ripple_events[label]:
            age = now-emitted
            if age >= time_to_fade:
                continue
            distance = np.maximum(0., np.linalg.norm(top[:,:,:2]-origin, axis=2)-radius)
            packet = np.exp(-((distance-.19*age)/.026)**2)
            temporal = (1.-np.exp(-age/.045))*np.exp(-age/.66)*(1.-(age/time_to_fade)**4)
            wave = np.sin(2.*np.pi*(distance-.25*age)/.033)
            # Quiet the last few millimetres against the tank and glass walls.
            wall = np.clip(radial[:,0,0]/.14,0.,1.)*np.clip((1.-radial[:,0,0])/.09,0.,1.)
            top[:,:,2] += amplitude*temporal*packet*wave*wall[:,None]
        if (np.max(np.abs(points[1:-2]-top)) < 5e-6
                and np.max(np.abs(points[-2:,:,:2]-cross_sections[1:])) < 5e-6
                and np.max(np.abs(points[-2:,0,2]-levels[1:])) < 5e-6):
            return
        points[1:-2] = top
        points[-2:,:,:2] = cross_sections[1:]
        points[-2:,:,2] = levels[1:,None]
        mesh.GetPointsAttr().Set(vectors(points.reshape(-1,3)))
        normals = np.zeros_like(points)
        tangent = np.roll(top,-1,axis=1)-np.roll(top,1,axis=1)
        normals[1:-2] = np.cross(tangent, np.gradient(top,axis=0))
        normals[0,:,2] = -1.
        normals[-2:,:,:2] = -directions
        normals /= np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1e-12)
        mesh.GetNormalsAttr().Set(vectors(normals.reshape(-1,3)))

    def update(self, dt, states):
        self.states = states
        t = self.runtime.steps/HZ
        for label, group in self.groups.items():
            dose = states[label+"_dose"]
            cup = states[label+"_beaker"]
            info = self.meta["objects"][label+"_beaker"]
            center = np.asarray(cup["position_m"])
            # Each newly submerged part of the cup adds one outgoing wave.
            # Its amplitude follows the measured speed of displaced bath water.
            events = self.ripple_events[label]
            if len(events) < 3 and np.linalg.norm(center[:2]-info["rack_position_m"][:2]) < .035:
                tilt = 2.*math.asin(min(1., np.linalg.norm(cup["quaternion_wxyz"][1:3])))
                foot = center[2]-eq.BEAKER_FOOT_RADIUS*math.sin(tilt)
                depth = info["bath_surface_z"]-foot
                if depth >= (0., .010, .022)[len(events)] and cup["linear_velocity_mps"][2] < -.005:
                    speed = -cup["linear_velocity_mps"][2]
                    amplitude = min(.00125, .00025+.010*speed)
                    events.append((t, center[:2], eq.BEAKER_FOOT_RADIUS, amplitude))
            water_z = center[2]+info["water_m"]
            floor_z = info["floor_m"]
            scoop_rotation = rotation(dose["quaternion_wxyz"])
            downhill = -scoop_rotation.apply([0.,1.,0.])[2]
            group.end_max_tilt_deg = max(group.end_max_tilt_deg, math.degrees(math.asin(np.clip(downhill,-1,1))))
            lip = np.asarray(dose["position_m"])+scoop_rotation.apply(eq.SCOOP_LIP)
            group.lip_positions.append(lip)
            if downhill > .59 and np.any(group.status == 0):
                if group.release_geometry is None:
                    group.release_geometry = {"lip_world_m": lip.tolist(),
                                              "cup_xy_m": center[:2].tolist(),
                                              "clearance_m": float(lip[2]-(center[2]+info["rim_m"]))}
                # Parceled dry outflow starts when the floor exceeds the
                # selected angle of repose. Each parcel follows gravity.
                group.release_credit += dt * (1800+1600*(downhill-.59))
                indices = np.flatnonzero(group.status == 0)[:int(group.release_credit)]
                if len(indices):
                    group.release_credit -= len(indices)
                    outlet = np.zeros((len(indices),3))
                    outlet[:,0] = group.initial[indices,0]*.8
                    outlet[:,2] = np.linspace(0,.002,len(indices))
                    group.position[indices] = lip+scoop_rotation.apply(outlet)
                    # Use the displacement of the actual outlet over the last
                    # four steps. A single PhysX grip-constraint velocity can
                    # spike at a stationary position and is not grain exit speed.
                    span = max(1,len(group.lip_positions)-1)*dt
                    lip_velocity = (lip-group.lip_positions[0])/span
                    group.velocity[indices] = lip_velocity+scoop_rotation.apply([0,.055,0])
                    group.status[indices] = 1
                    if not np.any(group.status == 0):
                        group.release_complete_time = t
            flight = np.flatnonzero(group.status == 1)
            if len(flight):
                group.velocity[flight,2] -= 9.81*dt
                group.position[flight] += group.velocity[flight]*dt
                crossed = flight[group.position[flight,2] <= water_z]
                radius = np.linalg.norm(group.position[crossed,:2]-center[:2],axis=1)
                captured = crossed[radius <= info["radius_m"]-.0005]
                missed = crossed[radius > info["radius_m"]-.0005]
                group.status[captured] = 2
                group.arrival[captured] = t
                group.position[captured] = rotation(cup["quaternion_wxyz"]).inv().apply(
                    group.position[captured] - center)
                if len(captured) and group.start is None:
                    group.start = t
                group.status[missed] = 4
            sinking = np.flatnonzero(group.status == 2)
            group.position[sinking,2] = np.maximum(floor_z+group.edge*.47,group.position[sinking,2]-.052*dt)
            group.status[sinking[group.position[sinking,2]<=floor_z+group.edge*.48]] = 3
            spilled = np.flatnonzero(group.status == 4)
            group.velocity[spilled,2] -= 9.81*dt
            group.position[spilled] += group.velocity[spilled]*dt
            group.position[spilled,2] = np.maximum(self.meta["task_frame_translation_m"][2]+eq.BATH_WATER,
                                                  group.position[spilled,2])
            timer = self.meta["timers"][label]
            start = timer["start"]["button_center_z"]-states[label+"_start_button"]["position_m"][2]
            seconds = timer["seconds"]["button_center_z"]-states[label+"_seconds_button"]["position_m"][2]
            group.update_timer(self.runtime.steps, start, seconds)
            elapsed = None if group.start is None else t-group.start
            if group.observation is None and elapsed is not None and elapsed+1e-8 >= self.exp["observation_s"]:
                rate = self.exp["illustrative_radius_decay_per_s"][label]
                remain, _ = group.masses(t,rate)
                group.observation = {"time_s": t, "elapsed_from_first_water_contact_s": elapsed,
                                     "recorded_residue_g": remain, "temperature_c": info["temperature_c"],
                                     "delivered_g": float(np.count_nonzero(group.arrival>=0)*group.mass/COUNT)}

    def state(self):
        result = {}
        t = self.runtime.steps/HZ
        for label, group in self.groups.items():
            remaining, _ = group.masses(t,self.exp["illustrative_radius_decay_per_s"][label])
            edges = [step / HZ for step in group.timer_edges]
            elapsed_steps = group.timer_elapsed_steps(self.runtime.steps)
            result[label] = {
                "loaded_g": float(np.count_nonzero(group.status==0)*group.mass/COUNT),
                "received_g": float(np.count_nonzero(group.arrival>=0)*group.mass/COUNT),
                "missed_g": float(np.count_nonzero(group.status==4)*group.mass/COUNT),
                "undissolved_g": remaining, "first_water_contact_s": group.start,
                "timer_start_s": edges[0] if edges else None,
                "timer_expiry_s": edges[0]+group.preset_seconds if edges else None,
                "timer_alarm_ack_s": edges[1] if len(edges) >= 2 else None,
                "timer_set_s": group.preset_seconds,
                "timer_setting_press_times_s": [step / HZ for step in group.setting_edges],
                "timer_press_times_s": edges,
                "timer_elapsed_s": elapsed_steps / HZ,
                "timer_display_s": group.timer_display_seconds(self.runtime.steps),
                "timer_running": len(edges) % 2 == 1 and elapsed_steps < group.preset_seconds * HZ,
                "timer_overrun_s": max(0., elapsed_steps / HZ - group.preset_seconds),
                "button_travel_m": group.max_travel,
                "observed": group.observation, "pour_geometry": group.release_geometry,
                "bath_ripple_sources": [{"time_s": emitted, "amplitude_m": amp}
                                        for emitted, _, _, amp in self.ripple_events[label]],
                "maximum_pour_tilt_deg": group.end_max_tilt_deg,
            }
        return result

    def sync_visuals(self):
        t = self.runtime.steps/HZ
        for label, group in self.groups.items():
            dose_state = self.states[label+"_dose"]
            p = group.position.copy()
            aboard = group.status == 0
            p[aboard] = (rotation(dose_state["quaternion_wxyz"]).apply(group.initial[aboard])
                         +dose_state["position_m"])
            _, fraction = group.masses(t,self.exp["illustrative_radius_decay_per_s"][label])
            scale = np.where(group.arrival>=0, fraction, 1.)*group.edge/.001
            # Keep the lowest crystal corner at the glass floor as it shrinks.
            settled = group.status == 3
            cup_name = label+"_beaker"
            floor = self.meta["objects"][cup_name]["floor_m"]
            p[settled, 2] = floor + .0005*scale[settled]*group.vertical_spans[settled]
            cup = self.states[cup_name]
            wet = group.arrival >= 0
            p[wet] = rotation(cup["quaternion_wxyz"]).apply(p[wet]) + cup["position_m"]
            instancer = UsdGeom.PointInstancer.Get(self.runtime.stage,
                self.meta["objects"][label+"_dose"]["crystals"])
            instancer.GetPositionsAttr().Set(vectors(p))
            instancer.GetProtoIndicesAttr().Set(Vt.IntArray(COUNT,0))
            instancer.GetScalesAttr().Set(vectors(np.repeat(scale[:,None],3,axis=1)))
            instancer.GetOrientationsAttr().Set(Vt.QuathArray([
                Gf.Quath(q[3], Gf.Vec3h(*q[:3])) for q in group.orient]))
            self.sync_bath(label, cup)
            seconds = group.timer_display_seconds(self.runtime.steps)
            if group.last_display == seconds:
                continue
            group.last_display = seconds
            reading = f"{seconds//3600:d}{(seconds//60)%60:02d}{seconds%60:02d}"
            colors = [LCD_ON if segment in LCD_SYMBOLS[int(digit)] else LCD_OFF
                      for digit in reading for segment in "abcdefg"]
            mesh = UsdGeom.Mesh.Get(self.runtime.stage, self.meta["timers"][label]["display"])
            mesh.GetDisplayColorPrimvar().Set(colors + [LCD_ON]*4)
