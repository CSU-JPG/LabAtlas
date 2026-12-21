"""Labware and measured material transfer for the preparation of the ammonia fountain."""


import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from . import beaker_liquid, operations as op, reaction_vfx as geometry

ROOT = "/World/Experiment/Preparation"

FLASK_OPENING = np.array([0.0, 0.0, 0.145])

GAS_OUTLET = np.array([0.0, 0.0, 0.054])

COLLECTOR_MOUTH = np.array([0.0, 0.0, 0.168])

PAPER_Y = np.linspace(-.057, .052, 110)

PAPER_HALF_WIDTH = .0055

PAPER_VERTICES = np.array([(x,y,0.) for y in PAPER_Y for x in (-PAPER_HALF_WIDTH,PAPER_HALF_WIDTH)])

PAPER_DRY_RGB = np.array([.68,.55,.23])

PAPER_WET_RGB = np.array([.54,.43,.165])

PAPER_BLUE_RGB = np.array([.074, .157, .320])

PAPER_RENDER_X = np.linspace(-PAPER_HALF_WIDTH, PAPER_HALF_WIDTH, 13)

PAPER_RENDER_VERTICES = np.array([(x, y, 0.) for y in PAPER_Y for x in PAPER_RENDER_X])

PAPER_SAMPLE = np.array([0.0, 0.045, .0005])

FOUNTAIN_STOPPER_Z = .134

FEED_OFFSET = np.array([.009, .003, .015])

FOUNTAIN_SEAL_BAND = (.026, .046)

COLLECTOR_THROAT_Z = .1692

INTAKE_LENGTH = .097

INTAKE_TIP = np.array([0.0, 0.0, 0.003])

INTAKE_CONNECTOR = np.array([0.0, 0.0, INTAKE_LENGTH])

VALVE_SHIFT = np.array([.052, .072, -.057])

VALVE_OUTLET = np.array([.062, -.015, .115]) + VALVE_SHIFT
VALVE_SADDLE_Y = .063

WEIGHING_FLOOR_Z = .005

GRAIN_PROPERTIES = {
    # Collision radius in m, representative density in kg/m³, minimum sampled charge in mg.
    "AmmoniumChloride": (.00115, 1300.0, 70.0),
    "SodiumHydroxide": (.00155, 2000.0, 140.0),
}

SCOOP_CENTER_Y = .064

SCOOP_RADIUS = np.array([.0104, .0220])

DOSE_MASS_MG = {"AmmoniumChloride": 245.0, "SodiumHydroxide": 395.0}

def _surface(stage, name, color, *, metal=0.0, roughness=0.34):
    material = UsdShade.Material.Define(stage, f"{ROOT}/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("PBR"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material

def _visible_material(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

def grain_scope(reagent):
    return f"{ROOT}/Grains_{reagent}"

def _make_crystals(stage, path, material):
    crystals = UsdGeom.PointInstancer.Define(stage, path)
    prototype = UsdGeom.Cube.Define(stage, path + "/Crystal")
    prototype.CreateSizeAttr(.001)
    _visible_material(prototype.GetPrim(), material)
    crystals.CreatePrototypesRel().SetTargets([prototype.GetPath()])
    crystals.CreatePositionsAttr([])
    crystals.CreateProtoIndicesAttr([])
    crystals.CreateIdsAttr([])
    crystals.CreateScalesAttr([])
    crystals.CreateOrientationsAttr([])
    return crystals

INTAKE_HOSE_LENGTH_M = .445


def configure_labware(stage):
    # A submillimetre visual clearance avoids coplanar RTX refraction at the glass foot.
    visuals = stage.GetPrimAtPath(ROOT + "/Generator/Visuals")
    clearance = visuals.GetAttribute("xformOp:translate:benchClearance")
    if not clearance:
        clearance = UsdGeom.Xformable(visuals).AddTranslateOp(opSuffix="benchClearance").GetAttr()
    clearance.Set(Gf.Vec3d(0.0, 0.0, .00015))
    ink = stage.GetPrimAtPath(ROOT + "/Generator/Visuals/Flask_Print_Decal/FlaskInkMesh")
    xform = UsdGeom.Xformable(ink)
    # Separate the printed surface from the refracting glass by about 0.2 mm.
    scale = ink.GetAttribute("xformOp:scale:printClearance")
    if not scale:
        scale = xform.AddScaleOp(opSuffix="printClearance").GetAttr()
    scale.Set(Gf.Vec3f(1.006, 1.006, 1.))

    scoop = UsdGeom.Mesh.Get(stage, ROOT + "/Spoon/Scoop")
    if not scoop.GetPrim().GetCustomDataByKey("matchedGrainSupport"):
        # The coarse collision hull can settle grains slightly below the smoothed
        # metal surface. Match the visible interior without changing scoop contact.
        points = np.asarray(scoop.GetPointsAttr().Get()).copy()
        rings = points.reshape(-1, 64, 3)
        outer, inner = np.split(rings, 2)
        thickness = inner[:, :, 2] - outer[::-1, :, 2]
        inner[:, :, 2] -= np.minimum(.00045, .65 * thickness.clip(min=0.))
        _, normals = geometry._closed_ring_faces_normals(points, len(rings), 64, open_center=True)
        scoop.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        scoop.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
        scoop.GetPrim().SetCustomDataByKey("matchedGrainSupport", True)

    # Extend the existing rear bracket to the underside of the stationary valve barrel.
    stand = "/World/Experiment/AmmoniaApparatus/StandFrame/"
    saddle = stage.GetPrimAtPath(stand + "ValveSaddle").GetAttribute("xformOp:translate")
    x, _, z = saddle.Get()
    saddle.Set(Gf.Vec3d(x, VALVE_SADDLE_Y, z))
    arm = UsdGeom.Cylinder.Get(stage, stand + "ValveSupportArm")
    shift = arm.GetPrim().GetAttribute("xformOp:translate")
    x, y, z = shift.Get()
    rear_y = y + arm.GetHeightAttr().Get() * .5
    shift.Set(Gf.Vec3d(x, (rear_y + VALVE_SADDLE_Y) * .5, z))
    arm.GetHeightAttr().Set(rear_y - VALVE_SADDLE_Y)


def _intake_hose_points(start, end, bench_height):
    t = np.linspace(0., 1., 27)[:, None]
    direction = end-start
    straight = start + t*direction
    chord = np.linalg.norm(direction)
    if chord >= INTAKE_HOSE_LENGTH_M:
        return straight
    lateral = np.cross(direction, [0.,0.,1.])
    span = np.linalg.norm(lateral)
    if span < 1e-6:
        lateral = np.array([1.,0.,0.])
    else:
        lateral /= span
    sag = lateral + np.array([0.,0.,-.26])
    bulge = np.sin(math.pi*t)*sag
    bottom = min(start[2], end[2], bench_height+.0032)
    low,high = 0.,INTAKE_HOSE_LENGTH_M/2
    for _ in range(15):
        mid = (low+high)/2
        path = straight + mid*bulge
        path[:,2] = np.maximum(bottom,path[:,2])
        if np.linalg.norm(np.diff(path,axis=0),axis=1).sum() < INTAKE_HOSE_LENGTH_M:
            low = mid
        else:
            high = mid
    return path


class _SupportedPowder:
    """Keep powder topology and texture fixed as its measured footprint changes."""

    def __init__(self, stage, path, material, volume, radius):
        self.pitch = .00060
        extent = np.array([.038, .038])
        half_cells = np.ceil(extent / self.pitch).astype(int)
        i, j = (np.arange(-n, n + 1) for n in half_cells)
        x, y = np.meshgrid(i * self.pitch, j * self.pitch)
        self.shape = x.shape
        self.grid_origin = -half_cells * self.pitch
        self.volume = volume
        self.kernel = 1.25 * radius / self.pitch
        self.coverage = None
        self.settled = False

        radial = np.sqrt((x / extent[0])**2 + (y / extent[1])**2).ravel()
        floor = np.full(x.size, WEIGHING_FLOOR_Z)
        self.floor = floor - .00029
        self.points = np.column_stack((x.ravel(), y.ravel(), self.floor)).astype(np.float32)
        width = self.shape[1]
        corners = np.arange(x.size).reshape(self.shape)[:-1, :-1].ravel()
        faces = corners[:, None] + np.array([0, 1, width + 1, width])
        faces = faces[np.all(radial[faces] < 1., axis=1)]
        mesh = UsdGeom.Mesh.Define(stage, path)
        self.points_attr = mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(self.points))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 4))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))

        original = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("PBR"))
        color = np.asarray(original.GetInput("diffuseColor").Get())
        noise = np.random.default_rng(3909).uniform(-1., 1., x.size)
        self.relief = .00015 * noise
        surface = _surface(stage, mesh.GetPrim().GetName(), color.tolist(), roughness=.94)
        shader = UsdShade.Shader.Get(stage, surface.GetPath().AppendChild("PBR"))
        reader = UsdShade.Shader.Define(stage, surface.GetPath().AppendChild("Color"))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        shader.GetInput("diffuseColor").ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
        mesh.CreateDisplayColorPrimvar("vertex").Set(Vt.Vec3fArray.FromNumpy(
            ((1.0 + .13 * noise[:, None]) * color).astype(np.float32)))
        _visible_material(mesh.GetPrim(), surface)

    def update(self, positions, present, step, hz):
        if self.coverage is None:
            self.coverage = present.astype(float)
            self.xy = positions[:, :2].copy()
        else:
            # Fade out departing parcels at their last supported location.
            elapsed = max(0, step - self.last_step) / hz
            self.xy[present] = positions[present, :2]
            self.coverage += -np.expm1(-elapsed / .087) * (present - self.coverage)
            self.coverage[self.coverage < .007] = 0.
            self.coverage[self.coverage > .993] = 1.
        self.last_step = step
        self.settled = np.array_equal(self.coverage, present)

        live = self.coverage > 0.
        grid = np.clip((self.xy[live] - self.grid_origin) / self.pitch, 0, np.asarray(self.shape[::-1]) - 1.001)
        idx = grid.astype(int)
        local = grid - idx
        volume = (self.volume * self.coverage)[live]
        heights = np.zeros(self.shape)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            weight = (local[:, 0] if dx else 1. - local[:, 0]) * (local[:, 1] if dy else 1. - local[:, 1])
            np.add.at(heights, (idx[:, 1] + dy, idx[:, 0] + dx), volume * weight)
        height = gaussian_filter(heights, self.kernel, mode="constant").ravel() / (.63 * self.pitch**2)
        self.points[:, 2] = self.floor + height + np.minimum(height / .0006, 1.) * self.relief
        self.points_attr.Set(Vt.Vec3fArray.FromNumpy(self.points))


def _paper_visual_mesh(mesh):
    width = len(PAPER_RENDER_X)
    faces = [j for row in range(len(PAPER_Y)-1) for col in range(width-1)
             for k in (row * width + col,) for j in (k, k+1, k+width+1, k+width)]
    with Sdf.ChangeBlock():
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(PAPER_RENDER_VERTICES.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces)//4, 4))
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateDisplayColorPrimvar("vertex").Set(
            Vt.Vec3fArray(len(PAPER_RENDER_VERTICES), Gf.Vec3f(*PAPER_DRY_RGB)))
    return mesh.GetDisplayColorPrimvar()

def _hose_wall(points, radius, bore):
    # Pad the ends to retain full cross sections with the existing sweep helper.
    u = 20
    path = np.vstack((2*points[0]-points[1], points, 2*points[-1]-points[-2]))
    ring = geometry.build_swept_tube_geom(path, np.full(len(path), radius), n_u=u)[0][1:-1]
    centers = points[:,None,:]
    inner = centers + (ring.reshape(-1,u,3)-centers)*(bore/radius)
    coords = np.vstack((ring, inner[::-1].reshape(-1,3)))
    faces, normals = geometry._closed_ring_faces_normals(coords, 2*len(points), u, open_center=True)
    return coords, faces, normals

class Preparation:
    """Sample spoon and flask poses at physics frequency for the powder transfers."""

    REAGENTS = ("AmmoniumChloride", "SodiumHydroxide")
    MOVABLE = ("Spoon", "Generator", "GasStopper", "TestPaper", "FountainStopper", "IntakeTube")

    def __init__(self, runtime):
        self.r = runtime
        self.objects = runtime.meta["objects"]
        self.contacts = op.Contacts(runtime)
        self.carried = None
        self.loaded = dict.fromkeys(self.REAGENTS, 0)
        self.in_spoon = dict.fromkeys(self.REAGENTS, 0)
        self.grains = {}
        self.grain_mass_mg = {}
        self.spoon_mass_mg = dict.fromkeys(self.REAGENTS, 0.0)
        self.loaded_mass_mg = dict.fromkeys(self.REAGENTS, 0.0)
        for reagent in self.REAGENTS:
            grains = UsdGeom.PointInstancer.Get(runtime.stage, grain_scope(reagent))
            radius, density, _ = GRAIN_PROPERTIES[reagent]
            scales = np.asarray(grains.GetScalesAttr().Get())
            self.grains[reagent] = grains.GetPositionsAttr()
            self.grain_mass_mg[reagent] = (4.0 / 3.0 * np.pi * radius**3 * density * 1e6
                                          * np.prod(scales, axis=1))
        self.crystals = {}
        # The fine crystals attached to each physics parcel keep their shape and IDs.
        rng = np.random.default_rng(39)
        grid = np.array([(x, y, z) for x in (-1., 0., 1.) for y in (-1., 0., 1.)
                         for z in (-1., 0., 1.) if abs(x) + abs(y) + abs(z) <= 2])
        self.crystal_offsets = .39 * grid + rng.uniform(-.04, .04, grid.shape)
        self.crystal_scale_per_m = rng.uniform(240., 330., grid.shape)
        self.crystal_rotations = Rotation.random(len(grid), random_state=rng).as_matrix()

        self.powder_cache = {}
        with np.load(Path(__file__).with_name("settled_reagents.npz"), allow_pickle=False) as charge:
            self.dish_visual_rest = {name: charge[name + "VisualRest"] for name in self.REAGENTS
                                     if name + "VisualRest" in charge}
        self.dish_motion = {}
        self.dish_surfaces = {}
        for reagent in self.REAGENTS:
            path = grain_scope(reagent)
            parcels = UsdGeom.PointInstancer.Get(runtime.stage, path)
            radius, density, _ = GRAIN_PROPERTIES[reagent]
            name = reagent + "Powder"
            material = UsdShade.Material.Get(runtime.stage, ROOT + "/Looks/" + name)
            crystals = _make_crystals(runtime.stage, path + "Crystals", material)
            radii = radius * np.asarray(parcels.GetScalesAttr().Get(), dtype=np.float32)
            self.crystals[reagent] = (parcels.GetOrientationsAttr(), crystals, radii)
            volume = self.grain_mass_mg[reagent] / (1e6 * density)
            self.dish_surfaces[reagent] = _SupportedPowder(
                runtime.stage, ROOT + "/" + reagent + "/Dish" + name, material, volume, radius)
        self.spilled = 0
        self.stopper_seated = False
        self._gas_seal_contact = False
        self.gas_seal_depth = 0.0
        self.generator_stopper_pose_m = [0.0, 0.0, 0.0]
        self.generator_stopper_angle_deg = 0.0
        self.gas_press_depth = 0.0
        self.fountain_press_depth = 0.0
        self.mix_travel_rad = 0.0
        self.mixed = False
        self._previous_tilt = None
        self.mouth = np.asarray(self.objects["AmmoniaApparatus"]["home_position_m"]) + COLLECTOR_MOUTH
        self.gas_fraction = 0.0
        self.paper_blue_fraction = 0.0
        self.paper_exposure_s = 0.
        self.delivering_gas = False
        self.mix_peak_rad = 0.
        self._shake_reference = None
        self._shake_origin = None
        self.mix_sweep_m = 0.
        self.paper_wet_s = 0.0
        self.paper_wet = False
        self.paper_wet_bands = np.zeros(len(PAPER_VERTICES))
        self.paper_wet_length = 0.
        paper_mesh = UsdGeom.Mesh.Get(runtime.stage, ROOT+"/TestPaper/Strip")
        if len(paper_mesh.GetPointsAttr().Get()) != len(PAPER_RENDER_VERTICES):
            self.paper_color = _paper_visual_mesh(paper_mesh)
        else:
            self.paper_color = paper_mesh.GetDisplayColorPrimvar()
        across = PAPER_RENDER_X / PAPER_HALF_WIDTH
        self._paper_wick_shift = .00135 * (.77 * np.sin(3.8 * across + .42)
                                          + .28 * np.sin(8.6 * across - .85))
        noise = np.random.default_rng(3903).normal(size=(len(PAPER_Y), len(PAPER_RENDER_X)))
        fibers = gaussian_filter(noise, (1.65, 1.25))
        self._paper_fibers = np.clip(1. + .12 * fibers / fibers.std(), .74, 1.26).reshape(-1, 1)
        self._last_paper_color = None
        self.air_displacement_s = 0.0
        self.collector_tip_offset = np.zeros(3)
        self.fountain_sealed = False
        self.fountain_seal_depth = 0.0
        self._seal_contact = False
        self._seal_window = deque(maxlen=30)
        self.intake_submerged = False
        self.intake_settled = False
        self.intake_recovering = False
        self.intake_path = self.objects["IntakeTube"]["root"]
        self.intake_rest_joint = None
        self._siphon_pose_signature = None
        self.siphon_points = None

    def close(self):
        self.contacts.close()

    def grasped(self, name):
        return any(self.contacts.bilateral(name, side) for side in ("left", "right"))

    def update(self, dt, frame):
        was_seated = self.stopper_seated
        self._read_generator(frame)
        if self.stopper_seated != was_seated or (not self.stopper_seated and self.r.steps % 4 == 0):
            self._read_grains(frame)
        self._read_paper(dt, frame)
        self._read_collector(dt, frame)
        self._read_plumbing(dt, frame)

    def _read_grains(self, frame):
        from omni.physx import get_physx_interface

        get_physx_interface().update_transformations(False, True, False, False)
        i, j = (self.r.body_index[name] for name in ("Spoon", "Generator"))
        spoon = Rotation.from_quat(np.roll(frame[1][i], -1)).inv()
        flask = Rotation.from_quat(np.roll(frame[1][j], -1)).inv()
        self.spilled = 0
        for reagent, positions in self.grains.items():
            xyz = np.asarray(positions.Get())
            local = spoon.apply(xyz - frame[0][i])
            r = np.linalg.norm((local[:,:2] - [0, SCOOP_CENTER_Y]) / SCOOP_RADIUS, axis=1)
            above_bowl = local[:,2] > (-.0043 + .0044 * r*r)
            payload = (r < .99) & above_bowl & (local[:,2] < .009)
            self.in_spoon[reagent] = int(payload.sum())
            self.spoon_mass_mg[reagent] = float(self.grain_mass_mg[reagent][payload].sum())
            local = flask.apply(xyz - frame[0][j])
            radius = np.interp(local[:,2], [.004,.017,.114,.145], [.037,.041,.014,.011])
            in_flask = (np.linalg.norm(local[:,:2], axis=1) < radius) & (local[:,2] >= .002) & (local[:,2] < .142)
            self.loaded[reagent] = int(in_flask.sum())
            self.loaded_mass_mg[reagent] = float(self.grain_mass_mg[reagent][in_flask].sum())
            jar = np.asarray(self.objects[reagent]["home_position_m"])
            on_bench = (xyz[:,2] < jar[2] + .004) & ~in_flask
            self.spilled += int(on_bench.sum())
        self.carried = max(self.in_spoon, key=self.in_spoon.get) if any(self.in_spoon.values()) else None

    def _read_generator(self, frame):
        g, s = (self.r.body_index[name] for name in ("Generator", "GasStopper"))
        flask_rotation = Rotation.from_quat(np.roll(frame[1][g], -1))
        stopper_rotation = Rotation.from_quat(np.roll(frame[1][s], -1))
        local_stop = flask_rotation.inv().apply(frame[0][s] - frame[0][g])
        relative_angle = (flask_rotation.inv() * stopper_rotation).magnitude()
        # The compliant shoulder starts 20.2 mm up the plug and lands
        # against the 145 mm lip, with room for up to 2.8 mm compression.
        aligned = (np.linalg.norm(local_stop[:2]) < .003 and .122 < local_stop[2] < .140
                   and relative_angle < .18)
        touching = self.contacts.touching_any(self.objects["GasStopper"]["root"], self.objects["Generator"]["root"])
        self._gas_seal_contact = bool(aligned and (touching or self._gas_seal_contact))
        self.gas_seal_depth = max(0.0, float(FLASK_OPENING[2]-local_stop[2])) if self._gas_seal_contact else 0.0
        self.generator_stopper_pose_m = local_stop.tolist()
        self.generator_stopper_angle_deg = float(np.rad2deg(relative_angle))
        if self.grasped("GasStopper"):
            self.gas_press_depth = max(self.gas_press_depth, self.gas_seal_depth)
        self.stopper_seated = bool(self.gas_seal_depth >= .0125)
        if not self.stopper_seated or not all(self.loaded_mass_mg[name] >= dose
                                                   for name, dose in DOSE_MASS_MG.items()):
            self._previous_tilt = None
            return
        tilt = flask_rotation.apply([0.0, 0.0, 1.0])
        held = self.grasped("Generator")
        if self._previous_tilt is not None and held:
            delta = float(np.linalg.norm(tilt - self._previous_tilt))
            if delta < .035:
                self.mix_travel_rad += delta
        self._previous_tilt = tilt if held else None
        if held:
            if self._shake_reference is None:
                self._shake_reference = tilt
                self._shake_origin = frame[0][g].copy()
            self.mix_sweep_m = max(self.mix_sweep_m,float(np.linalg.norm(frame[0][g,:2]-self._shake_origin[:2])))
            self.mix_peak_rad = max(self.mix_peak_rad,
                float(np.arccos(np.clip(np.dot(tilt,self._shake_reference),-1.,1.))))
        self.mixed = bool(self.mixed or (self.mix_travel_rad >= .60 and self.mix_peak_rad >= np.deg2rad(5.)))


    def _paper_tip(self, frame):
        i = self.r.body_index["TestPaper"]
        rot = Rotation.from_quat(np.roll(frame[1][i], -1))
        return frame[0][i] + rot.apply(PAPER_SAMPLE)

    def _read_paper(self, dt, frame):
        if not self.grasped("TestPaper"):
            return
        i = self.r.body_index["TestPaper"]
        rot = Rotation.from_quat(np.roll(frame[1][i], -1))
        section = frame[0][i] + rot.apply(PAPER_VERTICES)
        water = self.objects["LitmusWettingGlass"]
        depth = water["surface_height_m"] - section[:,2]
        dipped = (np.linalg.norm(section[:,:2] - water["home_position_m"][:2], axis=1) < .022
                  ) & (depth > .00008) & (depth < .006)
        if np.any(dipped):
            self.paper_wet_s += dt
            self.paper_wet_bands[dipped] = np.minimum(1.,self.paper_wet_bands[dipped]+dt/.17)
        bands = self.paper_wet_bands.reshape(-1,2)
        # Moisture spreads across the wetted section without advancing along the dry strip.
        bands += (bands.max(axis=1,keepdims=True)-bands)*(1.-np.exp(-dt/.58))
        wetted = bands.mean(axis=1)
        self.paper_wet_length = float(np.count_nonzero(wetted >= .25) * (PAPER_Y[1]-PAPER_Y[0]))
        self.paper_wet = self.paper_wet or (self.paper_wet_s >= .15 and self.paper_wet_length >= .005)

    def _read_collector(self, dt, frame):
        self.delivering_gas = False
        s = self.r.body_index["GasStopper"]
        stopper_rotation = Rotation.from_quat(np.roll(frame[1][s], -1))
        outlet = frame[0][s] + stopper_rotation.apply(GAS_OUTLET)
        passage = outlet - self.mouth
        self.collector_tip_offset = passage
        if self.mixed and self.stopper_seated:
            axis = stopper_rotation.apply([0.,0.,1.])
            at_rim = passage - axis * (passage[2] / max(axis[2], .1))
            self.delivering_gas = (
                np.linalg.norm(passage[:2]) < .0094 and .0055 < passage[2] < .016
                and np.linalg.norm(at_rim[:2]) < .006
                and self.grasped("Generator")
            )
            if self.delivering_gas:
                self.air_displacement_s += dt
                self.gas_fraction = min(1.0, self.gas_fraction + dt / 3.0)
        if self.paper_blue_fraction >= .995:
            return
        offset = self._paper_tip(frame) - self.mouth
        exposed = (self.delivering_gas and self.paper_wet
                   and self.grasped("TestPaper")
                   and np.linalg.norm(offset[:2]) < .023 and -.023 < offset[2] < -.002)
        self.paper_exposure_s = self.paper_exposure_s + dt if exposed else 0.
        if exposed and self.gas_fraction >= .96:
            front = float(np.clip((self.paper_exposure_s-7.0)/3.0,0.,1.))
            self.paper_blue_fraction = max(self.paper_blue_fraction,front*front*(3.-2.*front))

    def _read_plumbing(self, dt, frame):
        p, q, v = frame[:3]
        base = np.asarray(self.objects["AmmoniaApparatus"]["home_position_m"])
        idx = self.r.body_index["FountainStopper"]
        rot = Rotation.from_quat(np.roll(q[idx], -1))
        axis = rot.apply([0.0, 0.0, 1.0])
        throat_z = base[2] + COLLECTOR_THROAT_Z
        throat_on_axis = p[idx] + axis * ((throat_z - p[idx, 2]) / max(axis[2], .1))
        band_z = p[idx, 2] + axis[2] * np.asarray(FOUNTAIN_SEAL_BAND)
        self.fountain_seal_depth = max(0.0, float(band_z[1] - throat_z))
        engaged = (axis[2] > .996 and np.linalg.norm(throat_on_axis[:2] - base[:2]) < .0015
                   and band_z[0] < throat_z and self.fountain_seal_depth >= .004)
        touching = self.contacts.touching_any(
            self.objects["FountainStopper"]["root"], self.objects["AmmoniaApparatus"]["root"])
        self._seal_contact = bool(engaged and (touching or self._seal_contact))
        if self._seal_contact and self.grasped("FountainStopper"):
            self.fountain_press_depth = max(self.fountain_press_depth, self.fountain_seal_depth)
        if self._seal_contact:
            self._seal_window.append(p[idx].copy())
        else:
            self._seal_window.clear()
        self.fountain_sealed = bool(
            len(self._seal_window) == self._seal_window.maxlen
            and np.linalg.norm(np.ptp(np.asarray(self._seal_window),axis=0)) < .0005
        )
        idx = self.r.body_index["IntakeTube"]
        rot = Rotation.from_quat(np.roll(q[idx], -1))
        tube_axis = rot.apply([0., 0., 1.])
        self._settle_intake(dt, p[idx], q[idx], tube_axis, v[idx], frame[3][idx])
        tip = p[idx] + rot.apply(INTAKE_TIP)
        b = self.r.body_index["WaterBeaker"]
        beak_r = Rotation.from_quat(np.roll(q[b], -1))
        tip_local = beak_r.inv().apply(tip - p[b])
        volume = self.r.model.beaker_ml if self.r.model else 255.0
        inside = np.linalg.norm(tip_local[:2]) < .033 and .001 < tip_local[2] < beaker_liquid.RIM
        up = beak_r.inv().apply([0.,0.,1.])
        self.intake_submerged = bool(inside and volume > 0.
                                     and tip_local @ up < beaker_liquid.surface_height(up, volume) - .003)
        self.intake_settled = bool(self.intake_submerged and np.linalg.norm(v[idx]) < .017
                                  and not self.grasped("IntakeTube"))

    def _settle_intake(self, dt, position, orientation, axis, velocity, spin):
        spin_speed = np.linalg.norm(spin)
        slide_speed = np.linalg.norm(velocity[:2])
        if not self.intake_recovering and spin_speed < 6. and slide_speed < .25:
            return

        joint = self.intake_rest_joint
        parked = joint is not None and joint.GetJointEnabledAttr().Get()
        held = any(self.contacts.bilateral("IntakeTube", side) for side in ("left", "right"))
        self.intake_recovering = not held
        if held:
            if parked:
                joint.GetJointEnabledAttr().Set(False)
            return
        if parked:
            return

        if self.r.model is not None:
            bench = self.r.model.spill
            lower_end = position[2] + min(.002 * axis[2], .095 * axis[2])
            if (abs(axis[2]) < .04 and abs(lower_end - bench.hi[2]) < .007
                    and self.contacts.touching_any(self.intake_path, bench.table_path)):
                # Static contact holds the ungrasped tube where it landed, even if
                # a later brush would wake an ordinary sleeping body.
                if joint is None:
                    joint = UsdPhysics.FixedJoint.Define(self.r.stage, ROOT + "/IntakeTableRest")
                    joint.CreateJointEnabledAttr(False)
                    joint.CreateBody1Rel().SetTargets([self.intake_path])
                    joint.CreateCollisionEnabledAttr(True)
                    self.intake_rest_joint = joint
                with Sdf.ChangeBlock():
                    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*position))
                    joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(orientation[0]), Gf.Vec3f(*orientation[1:])))
                    joint.CreateJointEnabledAttr().Set(True)
                velocity[:] = spin[:] = 0.
                self.r.body_views["IntakeTube"].set_velocities(np.zeros((1, 6)))
                return

        # The loose hose dissipates the impact while gravity lowers the tube.
        damping = math.exp(-12. * dt)
        spin *= min(damping, 2. / max(spin_speed, 1e-8))
        velocity[:2] *= min(damping, .10 / max(slide_speed, 1e-8))
        velocity[2] = min(velocity[2], 0.)
        self.r.body_views["IntakeTube"].set_velocities(np.r_[velocity, spin][None, :])

    def _sync_plumbing(self):
        frame = self.r._frame_body_arrays()
        app = np.asarray(self.objects["AmmoniaApparatus"]["home_position_m"])
        def pose(name):
            idx = self.r.body_index[name]
            return frame[0][idx]-app, Rotation.from_quat(np.roll(frame[1][idx],-1))
        stop, stop_rot = pose("FountainStopper")
        intake, intake_rot = pose("IntakeTube")
        connector = intake + intake_rot.apply(INTAKE_CONNECTOR)
        tip = intake + intake_rot.apply(INTAKE_TIP)
        params = np.concatenate((stop, stop_rot.as_rotvec(), connector, tip))
        signature = np.round(params, 5).tobytes()
        if signature == self._siphon_pose_signature:
            return
        self._siphon_pose_signature = signature

        def bend(start, end, c0, c1):
            t = np.linspace(0.0,1.0,27)[:,None]
            a = 1-t
            return a**3*start + 3*a*a*t*c0 + 3*a*t*t*c1 + t**3*end

        bench_height = self.r.meta["task_frame_translation_m"][2] - app[2]
        intake_hose = _intake_hose_points(connector, VALVE_OUTLET, bench_height)
        lower = stop + stop_rot.apply(FEED_OFFSET)
        valve_input = np.array([.032,-.015,.115]) + VALVE_SHIFT
        valve_hose = bend(lower, valve_input, lower + stop_rot.apply([0,0,-.048]), valve_input+[-.025,0,0])
        inner_stem = stop + stop_rot.apply(np.array([
            FEED_OFFSET + [0.,0.,.004], [.006,.002,.032],
            [0.,0.,.052], [0.,0.,.087], [0.,0.,geometry.NOZZLE_TIP_Z-FOUNTAIN_STOPPER_Z],
        ]))
        self.siphon_points = np.vstack((
            np.linspace(tip, connector, 12, endpoint=False), intake_hose,
            np.linspace(VALVE_OUTLET,valve_input,6)[1:-1], valve_hose[::-1], inner_stem,
        ))
        for name, points in (("IntakeHose", intake_hose), ("ValveLine", valve_hose)):
            mesh = UsdGeom.Mesh.Get(self.r.stage, ROOT+"/"+name)
            geometry._apply_mesh(mesh, *_hose_wall(points, .0032, .0021))

    @property
    def ready_to_fountain(self):
        return self.gas_fraction >= .96 and self.fountain_sealed and self.intake_submerged

    def _sync_powder(self):
        p,q,*_ = self.r._frame_body_arrays()
        si = self.r.body_index["Spoon"]
        spoon = Rotation.from_quat(np.roll(q[si],-1))
        scoop_center = p[si] + spoon.apply([0., SCOOP_CENTER_Y, 0.])
        step, hz = self.r.steps, self.r.meta["physics_hz"]
        for reagent, position_attr in self.grains.items():
            orientation_attr, crystals, radii = self.crystals[reagent]
            world = np.asarray(position_attr.Get())
            dish_center = np.asarray(self.objects[reagent]["home_position_m"])
            in_dish = world - dish_center
            dish_visual = self._dish_powder_positions(reagent, in_dish, scoop_center-dish_center, step, hz)
            in_bowl = spoon.inv().apply(world-p[si])
            radial = (in_bowl[:,0]/SCOOP_RADIUS[0])**2 + ((in_bowl[:,1]-SCOOP_CENTER_Y)/SCOOP_RADIUS[1])**2
            bowl = (radial < 1.) & (in_bowl[:,2] >= -.0045+.0044*radial) & (in_bowl[:,2] < .012)
            on_dish = (~bowl & (np.linalg.norm(in_dish[:,:2],axis=1) < .042)
                       & (in_dish[:,2] >= .004) & (in_dish[:,2] < .026))
            surface = self.dish_surfaces[reagent]
            visible = np.flatnonzero(~on_dish)
            points = world[visible]
            orientations = np.asarray(orientation_attr.Get(), dtype=np.float16)[visible]
            signature = (visible.tobytes(), np.round(points, 5).tobytes(), orientations.tobytes(),
                         np.round(dish_visual[on_dish, :2], 5).tobytes())
            if self.powder_cache.get(reagent) == signature and surface.settled:
                continue
            surface.update(dish_visual, on_dish, step, hz)
            # Only the dish uses a smoothed surface. The same crystals fall
            # into the flask and stay there without switching render layers.
            count = len(self.crystal_offsets)
            ids = (visible[:, None] * count + np.arange(count)).ravel()
            rotations = (Rotation.from_quat(orientations).as_matrix()
                         if len(visible) else np.empty((0, 3, 3)))
            sizes = radii[visible, None, :]
            offsets = self.crystal_offsets * sizes
            centers = points[:, None, :] + np.einsum("nij,nkj->nki", rotations, offsets)
            scales = sizes * self.crystal_scale_per_m
            rotated = (rotations[:, None] @ self.crystal_rotations).reshape(-1, 3, 3)
            angles = Rotation.from_matrix(rotated).as_quat() if len(rotated) else np.empty((0, 4))
            with Sdf.ChangeBlock():
                indices = crystals.GetProtoIndicesAttr()
                if len(indices.Get()) != len(ids):
                    indices.Set(Vt.IntArray(len(ids), 0))
                crystals.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(ids))
                crystals.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(centers.reshape(-1, 3).astype(np.float32)))
                crystals.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales.reshape(-1, 3).astype(np.float32)))
                crystals.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(angles.astype(np.float16)))
            self.powder_cache[reagent] = signature

    def _dish_powder_positions(self, reagent, positions, scoop, step, hz):
        rest = self.dish_visual_rest.get(reagent)
        if rest is None:
            return positions
        motion = self.dish_motion.get(reagent)
        if motion is None:
            near = np.linalg.norm(scoop[:2]) < .055 and scoop[2] < .023
            disturbed = np.any((np.linalg.norm(positions[:, :2], axis=1) > .044)
                               | (positions[:, 2] > .028) | (positions[:, 2] < .0035))
            if not (near or disturbed):
                return rest
            motion = (positions.copy(), np.zeros((len(positions), 1)), rest.copy(), step)
        initial, released, display, last_step = motion
        travel = np.linalg.norm(positions-initial, axis=1, keepdims=True)
        weight = np.clip((travel-.00025)/.00155, 0., 1.)
        np.maximum(released, weight**2 * (3.-2.*weight), out=released)
        target = rest + released*(positions-rest)
        display += -np.expm1(-(step-last_step)/(hz*.115)) * (target-display)
        self.dish_motion[reagent] = (initial, released, display, step)
        return display

    def sync_visuals(self):
        self._sync_plumbing()
        self._sync_powder()
        signature = (round(self.paper_blue_fraction,3), np.round(self.paper_wet_bands,3).tobytes())
        if signature != self._last_paper_color:
            bands = self.paper_wet_bands.reshape(-1, 2)
            wetness = np.column_stack([
                np.interp(PAPER_Y + shift, PAPER_Y, band, left=0.)
                for band, shift in zip(
                    (bands[:, :1] + (bands[:, 1:] - bands[:, :1])
                     * ((PAPER_RENDER_X + PAPER_HALF_WIDTH) / (2 * PAPER_HALF_WIDTH))).T,
                    self._paper_wick_shift,
                )
            ])
            wetness = wetness.reshape(-1, 1)
            blue = self.paper_blue_fraction ** (1. + .8 * (1. - wetness))
            wet_color = PAPER_WET_RGB + blue * (PAPER_BLUE_RGB * self._paper_fibers - PAPER_WET_RGB)
            colors = PAPER_DRY_RGB + wetness * (wet_color - PAPER_DRY_RGB)
            self.paper_color.Set(Vt.Vec3fArray.FromNumpy(colors.astype(np.float32)))
            self._last_paper_color = signature

    def state(self):
        return dict(reagent_portions=dict(self.loaded), reagent_mass_mg=dict(self.loaded_mass_mg),
                    spoon_payload=self.carried, grains_in_spoon=dict(self.in_spoon), spilled_grains=self.spilled,
                    generator_sealed=self.stopper_seated, generator_press_depth_m=self.gas_press_depth,
                    generator_stopper_pose_m=self.generator_stopper_pose_m,
                    generator_stopper_angle_deg=self.generator_stopper_angle_deg,
                    mix_travel_rad=self.mix_travel_rad, mix_peak_deg=float(np.rad2deg(self.mix_peak_rad)), mix_sweep_m=self.mix_sweep_m, mixed=self.mixed,
                    collected_gas_fraction=self.gas_fraction, air_displacement_s=self.air_displacement_s,
                    collector_tip_offset_m=self.collector_tip_offset.tolist(),
                    litmus_wetted=self.paper_wet, litmus_wetting_s=self.paper_wet_s,
                    litmus_wet_length_m=self.paper_wet_length,
                    litmus_exposure_s=self.paper_exposure_s,
                    litmus_blue_length_m=self.paper_wet_length if self.paper_blue_fraction >= .95 else 0.,
                    litmus_blue_fraction=self.paper_blue_fraction, fountain_sealed=bool(self.fountain_sealed),
                    fountain_press_depth_m=self.fountain_press_depth,
                    fountain_seal_engagement_m=self.fountain_seal_depth,
                    intake_submerged=self.intake_submerged, intake_released_under_water=self.intake_settled)
