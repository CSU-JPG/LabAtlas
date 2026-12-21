"""Score density measurements, transfers and equipment returns independently."""

import math
from pathlib import Path

import numpy as np
from model.geometry import Geometry, rotation, speed, under
from simbench.config.task_config import load_task_config

STEPS = ("tare_scale","weigh_sample","fill_cylinder","return_supply","read_initial",
         "immerse_sample","read_displaced","return_sample","drain_cylinder","return_cylinder")


class Checks(Geometry):
    def __init__(self, workcell):
        self.completed, self.observed, self.ticks = {}, {}, {}
        self.water_reference = None
        self.sample_lifted = self.cylinder_moved = False
        self.r = workcell
        meta = workcell.meta
        self.a, self.x = meta["configuration"]["task"]["acceptance"], meta["experiment"]
        self.mass_tolerance_g = load_task_config(Path(__file__).resolve().parents[2]).absolute_tolerance_in("g")
        self.roots = {name: o["root"] for name,o in meta["objects"].items()}
        self.metal = np.concatenate([np.asarray(m["points_m"]) for m in meta["sample"]["metal_meshes"]])
        self.metal_volume_ml = 0.
        for mesh in meta["sample"]["metal_meshes"]:
            points, faces = np.asarray(mesh["points_m"]), np.asarray(mesh["triangles"],int)
            a,b,c = points[faces].transpose(1,0,2)
            self.metal_volume_ml += abs(np.einsum("ij,ij->i",a,np.cross(b,c)).sum()/6)*1e6
        self.gripper_geometry = self.gripper_shapes()
        self.tare_initial = workcell.model.tare_count

    def gripper_shapes(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        cache = UsdGeom.XformCache()
        result = []
        for side, hand in self.r.hands.items():
            for view in (hand,*self.r.fingers[side]):
                body = self.r.stage.GetPrimAtPath(view.paths[0])
                inv = cache.GetLocalToWorldTransform(body).GetInverse()
                points = []
                for prim in Usd.PrimRange(body):
                    if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                        transform = cache.GetLocalToWorldTransform(prim)*inv
                        points.extend(transform.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
                if points:
                    result.append((side,view,np.asarray(points)))
        return result


    def _credit(self, key, valid, hold, tick, spill, **evidence):
        if key in self.completed:
            return
        ticks = self.ticks.get(key, 0) + 1 if valid else 0
        self.ticks[key] = ticks
        measurement = dict(sim_time_s=tick / 240, stable_s=ticks / 240, spill_ml=spill, **{
            k: v.item() if isinstance(v, np.generic) else v for k, v in evidence.items()})
        self.observed[key] = measurement
        if ticks >= max(1, math.ceil(hold * 240)):
            self.completed[key] = measurement

    def observe(self, tick):
        if len(self.completed) == len(STEPS):
            return
        s = self.r.read_state()
        a, x, meta = self.a, self.x, self.r.meta
        scale, water, geometry, objects = s["scale"], s["water"], s["sample_geometry"], s["objects"]
        cylinder = objects["cylinder"]
        z = water["cylinder"]
        sample = objects["sample"]
        position = np.asarray(sample["position_m"])
        vertices = rotation(sample).apply(self.metal) + position
        upright = rotation(cylinder).as_matrix()[2, 2] > .99
        supply_ml, cylinder_ml, waste_ml = [float(water[n]["volume_ml"]) for n in ("water_cup", "cylinder", "waste_cup")]
        spill = float(s["water_spill_ml"])
        valid_amount = abs(cylinder_ml - x["initial_water_ml"]) <= a["initial_volume_tolerance_ml"]
        reading = self.round_reading(z["graduated_reading_ml"])
        stable = z["motion_mps"] <= a["reading_water_speed_max_mps"] and reading is not None
        dry = s["sample_immersed_volume_ml"] < 1e-6
        if upright and dry and stable and valid_amount:
            self.water_reference = (cylinder_ml, reading)
        transfer = self.r.model.transferred_between
        spills = self.r.model.spilled_from

        if "tare_scale" not in self.completed:
            button = self.roots["tare_button"]
            contact = any(((under(row["actor0"], button) and row["actor1"].startswith("/World/DualArm/"))
                           or (under(row["actor1"], button) and row["actor0"].startswith("/World/DualArm/")))
                          and np.linalg.norm(row["impulse_Ns"]) > 1e-8 for row in self.pairs())
            valid = (contact and scale["button_displacement_m"] >= meta["balance"]["tare_trigger_displacement_m"]
                     and scale["tare_count"] > self.tare_initial and scale["tare_last_time_s"] == s["time_s"]
                     and abs(scale["display_mass_g"]) <= a["mass_reading_resolution_g"]
                     and abs(scale["tare_offset_g"]) <= a["mass_reading_resolution_g"])
            self._credit("tare_scale", valid, 0, tick, spill, scale=scale)
        if "weigh_sample" not in self.completed:
            pan = np.asarray(objects["balance"]["position_m"]) + meta["balance"]["pan_local_m"]
            pan_contacts = [row for row in self.pairs() if "WeighingPan" in row["collider0"] + row["collider1"]]
            pan_contact = any(under(row[k], self.roots["sample"]) for row in pan_contacts for k in ("actor0", "actor1"))
            ring_pan = any(under(row[k], self.roots["ring"]) for row in pan_contacts for k in ("actor0", "actor1"))
            center = float(np.linalg.norm(position[:2] - pan[:2]))
            valid = (pan_contact and center <= a["pan_center_tolerance_m"]
                     and abs(geometry["lowest_world_z_m"] - pan[2]) < .002
                     and speed(sample) <= a["released_speed_max_mps"] and self.withdrawn("sample", s)
                     and abs(scale["display_mass_g"] - x["dry_sample_mass_g"]) <= self.mass_tolerance_g
                     and dry and not ring_pan and scale["stable"]
                     and np.linalg.norm(np.asarray(objects["ring"]["position_m"])[:2] - pan[:2]) > meta["balance"]["pan_radius_m"]
                     and self.withdrawn("tare_button", s, .035) and not self.robot_contact("balance"))
            self._credit("weigh_sample", valid, x["weigh_wait_s"], tick, spill,
                         mass_g=scale["display_mass_g"], scale=scale, center_error_m=center, pan_contact=pan_contact)

        full_transfer = x["initial_water_ml"] - a["initial_volume_tolerance_ml"]
        empty_supply = supply_ml <= a["water_residual_max_ml"]
        filled = transfer.get(("water_cup", "cylinder"), 0.)
        self._credit("fill_cylinder", empty_supply and valid_amount and filled >= full_transfer
                     and spills["water_cup"] <= a["spill_max_ml"], 0, tick, spill,
                     supply_ml=supply_ml, cylinder_ml=cylinder_ml, transferred_ml=filled,
                     supply_spill_ml=spills["water_cup"])
        self._credit("return_supply", empty_supply and self.home("water_cup", s) and self.withdrawn("water_cup", s),
                     0, tick, spill, supply_ml=supply_ml, cylinder_ml=cylinder_ml, supply_pose=objects["water_cup"])
        self._credit("read_initial", valid_amount and upright and stable and dry, x["water_wait_s"], tick, spill,
                     supply_ml=supply_ml, cylinder_ml=cylinder_ml, reading_ml=reading, surface_speed_m_s=z["motion_mps"])

        if "read_displaced" not in self.completed:
            floor = cylinder["position_m"][2] + meta["objects"]["cylinder"]["inner_floor_local_m"]
            local = rotation(cylinder).inv().apply(vertices - cylinder["position_m"])
            gap = float(meta["objects"]["cylinder"]["opening_radius_m"] - np.linalg.norm(local[:, :2], axis=1).max())
            bottom = geometry["lowest_world_z_m"] - floor
            ring_held = self.robot_contact("ring")
            reference_ml, reading_before = self.water_reference if self.water_reference is not None else (None, None)
            same_water = reference_ml is not None and abs(cylinder_ml - reference_ml) <= .20
            immersion = (upright and gap >= .0001 and abs(s["sample_immersed_volume_ml"] - self.metal_volume_ml) < .001
                         and z["immersed_solid_ml"] >= self.metal_volume_ml - .001 and ring_held
                         and not self.robot_contact("sample") and geometry["top_immersion_m"] >= .001
                         and bottom >= x["sample_bottom_clearance_m"] - 1e-5
                         and self.grippers_above_water(z["free_surface_world_z_m"]))
            evidence = dict(top_immersion_m=geometry["top_immersion_m"], bottom_clearance_m=bottom,
                            bore_clearance_m=gap, ring_held=ring_held,
                            immersed_metal_ml=s["sample_immersed_volume_ml"], cylinder_ml=cylinder_ml,
                            reference_water_ml=reference_ml)
            self._credit("immerse_sample", immersion, 0, tick, spill, **evidence)
            comparable = immersion and same_water and stable and reading > reading_before
            self._credit("read_displaced", comparable, x["immersion_wait_s"], tick, spill, **evidence,
                         reading_ml=reading, initial_reading_ml=reading_before, surface_speed_m_s=z["motion_mps"])

        if "return_sample" not in self.completed:
            tray = meta["tray"]
            tx, ty, tz = tray["position_m"]
            floor_z = tz + tray["inner_floor_z_m"]
            if geometry["lowest_world_z_m"] >= floor_z + .008:
                self.sample_lifted = self.sample_lifted or self.robot_contact("sample") or self.robot_contact("ring")
            low, high = vertices.min(axis=0), vertices.max(axis=0)
            xmin, xmax, ymin, ymax = tray.get("support_local_box_m", [-.07, .07, -.04, .04])
            ontray = (self.sample_lifted and self.touches(self.roots["sample"], tray["root"])
                      and low[0] >= tx + xmin and high[0] <= tx + xmax and low[1] >= ty + ymin and high[1] <= ty + ymax
                      and abs(geometry["lowest_world_z_m"] - floor_z) < .002 and speed(sample) <= a["released_speed_max_mps"]
                      and self.withdrawn("sample", s) and self.withdrawn("ring", s))
            self._credit("return_sample", ontray, .25, tick, spill, sample_pose=sample, previously_lifted=self.sample_lifted)

        minimum_waste = x["initial_water_ml"] - a["water_residual_max_ml"] - a["spill_max_ml"]
        drained_to_waste = transfer.get(("cylinder", "waste_cup"), 0.)
        self._credit("drain_cylinder", cylinder_ml <= a["water_residual_max_ml"] and waste_ml >= minimum_waste
                     and drained_to_waste >= minimum_waste and spills["cylinder"] <= a["spill_max_ml"],
                     0, tick, spill, cylinder_ml=cylinder_ml, waste_ml=waste_ml, transferred_ml=drained_to_waste,
                     cylinder_spill_ml=spills["cylinder"])
        if "return_cylinder" not in self.completed:
            home_position = meta["objects"]["cylinder"]["home_position_m"]
            away = np.linalg.norm(np.asarray(cylinder["position_m"]) - home_position) > a["home_position_tolerance_m"]
            if away or not upright:
                self.cylinder_moved = self.cylinder_moved or self.robot_contact("cylinder") or drained_to_waste > 0
            self._credit("return_cylinder", self.cylinder_moved and upright and self.home("cylinder", s)
                         and self.withdrawn("cylinder", s), .25, tick, spill, cylinder_ml=cylinder_ml,
                         waste_ml=waste_ml, cylinder_pose=cylinder, previously_moved=self.cylinder_moved)

    def result(self):
        checks = {}
        for key in STEPS:
            passed = key in self.completed
            evidence = self.completed.get(key, self.observed.get(key, {}))
            checks[key] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        if "weigh_sample" in self.completed and "read_displaced" in self.completed:
            reading = self.completed["read_displaced"]
            displacement = reading["reading_ml"] - reading["initial_reading_ml"]
            evidence = checks["read_displaced"]["evidence"]
            evidence["displaced_ml"] = displacement
            evidence["density_g_ml"] = self.completed["weigh_sample"]["mass_g"] / displacement
        return {"scoring_policy": "independent_progress", "success": len(self.completed) == len(STEPS),
                "scoring_checks": checks}


    def round_reading(self, value):
        r = self.a["cylinder_reading_resolution_ml"]
        return round(value/r)*r if value is not None else None

