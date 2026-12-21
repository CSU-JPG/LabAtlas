"""Physically grounded process model for the Mo154 Molybdenum Blue reaction."""

import math
import numpy as np
from scipy.spatial.transform import Rotation

from . import reaction_vfx


def _rot(q_wxyz):
    return Rotation.from_quat(np.roll(np.asarray(q_wxyz, dtype=float), -1))


def _clip(v, lo, hi):
    return float(max(lo, min(hi, v)))


class ProcessModel:
    """Mass-conservative liquid, solid dissolution, zinc transfer, dropper pulses, and Mo154 kinetics."""

    SALT_MASS_KG = 0.0018
    ZINC_CHARGE_KG = 0.0078
    ZINC_DENSITY_KG_M3 = 7140.0
    INITIAL_MOLY_ML = 15.0
    INITIAL_HCL_BOTTLE_ML = 28.0
    DROP_ML = 0.055
    MAX_PIPETTE_ML = 0.85
    STIR_TARGET_PATH_M = 0.14

    def __init__(self, runtime):
        self.r = runtime
        self.zinc_count = int(runtime.meta["experiment"]["zinc_pellet_count"])
        self.zinc_pellet_kg = self.ZINC_CHARGE_KG / self.zinc_count
        self.vfx = reaction_vfx.ReactionVFX(runtime.stage, self.zinc_count)
        self.zinc_settled = []
        self.events = []

        self.dissolved_fraction = 0.0
        self.stir_path_m = 0.0
        self.stir_complete = False
        self._prev_rod_tip_beaker = None

        self.molybdate_beaker_ml = self.INITIAL_MOLY_ML
        self.molybdate_emitted_ml = 0.0
        self._stream_nodes = []
        self._stream_contact = None
        self.zinc_in_cup = self.zinc_count
        self.zinc_emitted_count = 0
        self._zn_emit_acc = 0.0
        self.zinc_in_tube = 0
        self.spilled_zinc_count = 0

        self.hcl_bottle_ml = self.INITIAL_HCL_BOTTLE_ML
        self.hcl_pipette_ml = 0.0
        self.hcl_emitted_ml = 0.0
        self.hcl_aspirated = False
        self._prev_squeeze_frac = 0.0
        self._squeeze_peak_in_bottle = 0.0
        self._drop_armed = True
        self.drops_discharged = 0
        self.drops_landed = 0

        self.tube_liquid_ml = 0.0
        self.spilled_ml = 0.0
        self.solution_spilled_ml = 0.0
        self.last_ripple_age_s = None
        self.acid_factor = 0.0
        self.reaction_time_s = 0.0
        self.reaction_started = False

        self.zinc_cup_tilt_deg = 0.0
        self.moly_beaker_tilt_deg = 0.0
        self.moly_beaker_up_local = np.array([0.0, 0.0, 1.0])
        self.zinc_flight = []
        self.liquid_flight = []
        self._pendant_drop = {'visible': False, 'tip_world': [0.0, 0.0, 0.0], 'radius_m': 0.0}
        self._rng = np.random.default_rng(38)

        # Initialize native rigid-body content masses
        self._sync_masses()
        self.sync_visuals()

    def _record_event(self, kind, **data):
        self.events.append({"time_s": round(self.r.steps / 240.0, 4), "event": kind, **data})

    def _body(self, frame, name):
        idx = self.r.body_index[name]
        p = frame[0][idx]
        q = frame[1][idx]
        v = frame[2][idx]
        return np.asarray(p, dtype=float), _rot(q), np.asarray(v, dtype=float)

    def _bulb_squeeze(self, frame, p_pip, r_pip):
        p_l = np.asarray(frame[0][self.r.body_index["BulbLeft"]], dtype=float)
        p_r = np.asarray(frame[0][self.r.body_index["BulbRight"]], dtype=float)
        dx_l = float(r_pip.inv().apply(p_l - p_pip)[0])
        dx_r = float(r_pip.inv().apply(p_r - p_pip)[0])
        squeeze_m = max(0.0, dx_l) + max(0.0, -dx_r)
        return _clip(squeeze_m / 0.008, 0.0, 1.0), squeeze_m

    def update(self, dt):
        frame = self.r._frame_body_arrays()
        p_tube, r_tube, _ = self._body(frame, "ReactionTube")
        p_zn, r_zn, _ = self._body(frame, "ZincCup")
        p_mo, r_mo, v_mo = self._body(frame, "MolybdateBeaker")
        p_rod, r_rod, _ = self._body(frame, "StirringRod")
        p_pip, r_pip, _ = self._body(frame, "HClDropperBottle")

        mouth_world = p_tube + r_tube.apply(self.r.meta["objects"]["ReactionTube"]["opening_local_m"])
        tube_axis = r_tube.apply([0.0, 0.0, 1.0])
        table_z = float(self.r.meta["task_frame_translation_m"][2])

        # 1. Dissolution via real circular StirringRod tip trajectory inside MolybdateBeaker
        rod_tip_local = np.asarray(self.r.meta["objects"]["StirringRod"]["tip_local_m"], dtype=float)
        rod_tip_world = p_rod + r_rod.apply(rod_tip_local)
        tip_in_beaker = r_mo.inv().apply(rod_tip_world - p_mo)
        r_tip_beaker = math.hypot(float(tip_in_beaker[0]), float(tip_in_beaker[1]))
        if (
            self.molybdate_beaker_ml > 5.0
            and r_tip_beaker <= 0.0215
            and 0.002 <= float(tip_in_beaker[2]) <= 0.036
        ):
            cur_xy = np.array([tip_in_beaker[0], tip_in_beaker[1]], dtype=float)
            if self._prev_rod_tip_beaker is not None:
                step_d = float(np.linalg.norm(cur_xy - self._prev_rod_tip_beaker))
                speed_xy = step_d / max(1e-9, dt)
                if 0.005 <= speed_xy <= 0.45:
                    self.stir_path_m += step_d
                    self.dissolved_fraction = _clip(self.stir_path_m / self.STIR_TARGET_PATH_M, 0.0, 1.0)
                    if not self.stir_complete and self.dissolved_fraction >= 1.0:
                        self.stir_complete = True
                        self._record_event("stir_complete", stir_path_m=round(self.stir_path_m, 4))
            self._prev_rod_tip_beaker = cur_xy
        else:
            self._prev_rod_tip_beaker = None

        # 2. Pouring Zinc granules from ZincCup (wait until steep tilt slides bed to lip)
        zn_up = r_zn.apply([0.0, 0.0, 1.0])
        zn_tilt = math.degrees(math.acos(_clip(zn_up[2], -1.0, 1.0)))
        self.zinc_cup_tilt_deg = float(zn_tilt)
        if zn_tilt >= 54.0 and self.zinc_in_cup > 0:
            lip_world = p_zn + r_zn.apply(self.r.meta["objects"]["ZincCup"]["lip_local_m"])
            rate = (14.0 + 0.30 * (zn_tilt - 54.0)) * self.zinc_count / 52.0
            self._zn_emit_acc += rate * dt
            while self._zn_emit_acc >= 1.0 and self.zinc_in_cup > 0:
                self._zn_emit_acc -= 1.0
                self.zinc_in_cup -= 1
                self.zinc_emitted_count += 1
                spawn = lip_world + self._rng.normal(0.0, 0.00065, size=3)
                vel = r_zn.apply([-0.06, 0.0, -0.02])
                to_mouth = mouth_world[:2] - spawn[:2]
                height = spawn[2] - mouth_world[2]
                if np.linalg.norm(to_mouth) <= 0.020 and height >= 0.0:
                    vel[2] = min(vel[2], -0.03)
                    time_to_mouth = (vel[2] + math.sqrt(vel[2] ** 2 + 2.0 * 9.81 * height)) / 9.81
                    vel[:2] = 0.8 * to_mouth / max(0.036, time_to_mouth)
                    vel[:2] += self._rng.normal(0.0, 0.007, size=2)
                q0 = self._rng.normal(size=4)
                q0 /= max(1e-9, float(np.linalg.norm(q0)))
                self.zinc_flight.append({
                    "id": self.zinc_emitted_count - 1,
                    "pos": spawn,
                    "inside": False,
                    "vel": vel,
                    "quat": q0.tolist(),
                    "ang_vel": self._rng.uniform(-16.0, 16.0, size=3),
                    "proto": (self.zinc_emitted_count - 1) % 6,
                })

        # 3. Continuous parabolic pouring stream of (NH4)2MoO4 solution from MolybdateBeaker
        mo_up = r_mo.apply([0.0, 0.0, 1.0])
        mo_tilt = math.degrees(math.acos(_clip(mo_up[2], -1.0, 1.0)))
        self.moly_beaker_tilt_deg = float(mo_tilt)
        self.moly_beaker_up_local = r_mo.as_matrix()[2]
        if mo_tilt >= 44.0 and self.molybdate_beaker_ml > 0.0:
            lip_world = p_mo + r_mo.apply(self.r.meta["objects"]["MolybdateBeaker"]["lip_local_m"])
            rate_ml_s = min(self.molybdate_beaker_ml / dt, 4.8 * _clip((mo_tilt - 42.0) / 36.0, 0.25, 1.0))
            dm = rate_ml_s * dt
            self.molybdate_beaker_ml = max(0.0, self.molybdate_beaker_ml - dm)
            self.molybdate_emitted_ml += dm
            d_xy = float(np.linalg.norm(lip_world[:2] - mouth_world[:2]))
            vel = r_mo.apply([-0.08, 0.0, -0.04])
            if d_xy <= 0.042 and lip_world[2] >= mouth_world[2] - 0.005:
                hor = mouth_world[:2] - lip_world[:2]
                vel[:2] = hor * 4.8
                vel[2] = min(vel[2], -0.06)
            self._stream_nodes.append({
                "pos": lip_world.copy(),
                "vel": vel,
                "ml": float(dm),
                "rate_ml_s": float(rate_ml_s),
                "age_s": 0.0,
            })

        # 4. HCl Dropper Pipette squeeze / aspirate / drop emission
        squeeze_frac, squeeze_m = self._bulb_squeeze(frame, p_pip, r_pip)
        pip_tip_world = p_pip + r_pip.apply(self.r.meta["objects"]["HClDropperBottle"]["tip_local_m"])
        bottle_base = np.asarray(self.r.meta["objects"]["HClDropperBottle"]["bottle_base_world_m"], dtype=float)
        in_bottle = (
            math.hypot(float(pip_tip_world[0] - bottle_base[0]), float(pip_tip_world[1] - bottle_base[1])) <= 0.015
            and (bottle_base[2] + 0.004) <= float(pip_tip_world[2]) <= (bottle_base[2] + 0.058)
        )
        if in_bottle:
            self._squeeze_peak_in_bottle = max(self._squeeze_peak_in_bottle, squeeze_frac)
            if self._prev_squeeze_frac - squeeze_frac > 0.002 and self._squeeze_peak_in_bottle >= 0.30:
                draw = min(self.MAX_PIPETTE_ML - self.hcl_pipette_ml, self.hcl_bottle_ml, 1.45 * (self._prev_squeeze_frac - squeeze_frac))
                if draw > 0.0:
                    self.hcl_pipette_ml += draw
                    self.hcl_bottle_ml -= draw
                    if not self.hcl_aspirated and self.hcl_pipette_ml >= 0.45:
                        self.hcl_aspirated = True
                        self._record_event("hcl_aspirated", hcl_pipette_ml=round(self.hcl_pipette_ml, 4))

        z_liq_world = float(p_tube[2]) + self.tube_surface_z()
        over_tube = (
            math.hypot(float(pip_tip_world[0] - mouth_world[0]), float(pip_tip_world[1] - mouth_world[1])) <= 0.011
            and float(pip_tip_world[2]) >= z_liq_world + 0.003
            and float(pip_tip_world[2]) <= float(mouth_world[2]) + 0.065
        )
        if squeeze_frac <= 0.42:
            self._drop_armed = True
        pendant_frac = _clip((squeeze_frac - 0.38) / 0.30, 0.0, 1.0) if (over_tube and self._drop_armed and self.hcl_pipette_ml >= self.DROP_ML * 0.9) else 0.0
        self._pendant_drop = {
            "visible": pendant_frac > 0.04,
            "tip_world": pip_tip_world.tolist(),
            "radius_m": float(0.00055 + 0.00125 * (pendant_frac ** 0.72)) if pendant_frac > 0.04 else 0.0,
        }
        if over_tube and self._drop_armed and squeeze_frac >= 0.68 and self.hcl_pipette_ml >= self.DROP_ML * 0.9:
            self._drop_armed = False
            self._pendant_drop["visible"] = False
            drop_ml = min(self.DROP_ML, self.hcl_pipette_ml)
            self.hcl_pipette_ml -= drop_ml
            self.hcl_emitted_ml += drop_ml
            self.drops_discharged += 1
            self.liquid_flight.append({
                "pos": (pip_tip_world - np.array([0.0, 0.0, 0.0020], dtype=float)),
                "vel": np.array([0.0, 0.0, -0.075], dtype=float),
                "ml": float(drop_ml),
                "r": 0.00180,
                "kind": "hcl",
            })
            self._record_event("hcl_drop_discharged", count=self.drops_discharged, squeeze_frac=round(squeeze_frac, 3))
        self._prev_squeeze_frac = squeeze_frac

        # 5. Ballistic advance for flying zinc pellets & liquid drops
        g = np.array([0.0, 0.0, -9.81], dtype=float)
        new_z_flt = []
        opening_z = self.r.meta["objects"]["ReactionTube"]["opening_local_m"][2]
        tube_inverse = r_tube.inv()
        pellet_limit = reaction_vfx.TUBE_R_INNER - 0.00225
        for zp in self.zinc_flight:
            previous = tube_inverse.apply(zp["pos"] - p_tube)
            zp["vel"] = zp["vel"] + g * dt
            zp["pos"] = zp["pos"] + zp["vel"] * dt
            r_cur = Rotation.from_quat(zp["quat"])
            r_nxt = Rotation.from_rotvec(zp["ang_vel"] * dt) * r_cur
            zp["quat"] = r_nxt.as_quat().tolist()
            loc = tube_inverse.apply(zp["pos"] - p_tube)
            if not zp["inside"] and previous[2] >= opening_z > loc[2]:
                u = (previous[2] - opening_z) / (previous[2] - loc[2])
                opening_xy = previous[:2] + u * (loc[:2] - previous[:2])
                zp["inside"] = np.linalg.norm(opening_xy) < pellet_limit
            if zp["inside"]:
                slot = self.vfx.zinc_bed_slots[self.zinc_in_tube]
                radius = np.linalg.norm(loc[:2])
                if loc[2] <= slot[2]:
                    loc[2] = slot[2]
                depth = max(0.0, reaction_vfx.TUBE_Z_CENTER - loc[2])
                radial_limit = math.sqrt(max(0.0, pellet_limit ** 2 - depth ** 2))
                if radius > radial_limit:
                    normal = loc[:2] / radius
                    loc[:2] = normal * radial_limit
                    velocity = tube_inverse.apply(zp["vel"])
                    velocity[:2] -= 1.30 * max(0.0, float(velocity[:2] @ normal)) * normal
                    zp["vel"] = r_tube.apply(velocity)
                    zp["pos"] = p_tube + r_tube.apply(loc)
                if loc[2] <= slot[2]:
                    self.zinc_settled.append({
                        "id": zp["id"], "proto": zp["proto"], "quat": zp["quat"],
                        "impact": loc.copy(), "slot": slot,
                        "impact_step": self.r.steps,
                    })
                    self.zinc_in_tube += 1
                    continue
            if float(zp["pos"][2]) <= table_z + 0.002:
                self.spilled_zinc_count += 1
                self.vfx.spills.land_zinc(zp, table_z)
            else:
                new_z_flt.append(zp)
        self.zinc_flight = new_z_flt

        new_l_flt = []
        for lp in self.liquid_flight:
            lp["vel"] = lp["vel"] + g * dt
            lp["pos"] = lp["pos"] + lp["vel"] * dt
            loc = r_tube.inv().apply(lp["pos"] - p_tube)
            radial = math.hypot(float(loc[0]), float(loc[1]))
            z_cur_surf = self.tube_surface_z()
            if radial <= 0.0155 and float(loc[2]) <= max(z_cur_surf + 0.001, 0.004):
                self.tube_liquid_ml += lp["ml"]
                self.last_ripple_age_s = 0.0
                if lp["kind"] == "hcl":
                    self.drops_landed += 1
                    self.acid_factor = _clip(self.drops_landed / 5.0, 0.0, 1.0)
                    self._record_event("hcl_drop_landed", count=self.drops_landed, acid_factor=round(self.acid_factor, 3))
            elif float(lp["pos"][2]) <= table_z + 0.002:
                self.spilled_ml += lp["ml"]
                self.vfx.spills.land_liquid(lp, table_z)
            else:
                new_l_flt.append(lp)
        self.liquid_flight = new_l_flt

        new_stream = []
        self._stream_contact = None
        for sn in self._stream_nodes:
            sn["vel"] = sn["vel"] + g * dt
            sn["pos"] = sn["pos"] + sn["vel"] * dt
            sn["age_s"] += dt
            loc = r_tube.inv().apply(sn["pos"] - p_tube)
            radial = math.hypot(float(loc[0]), float(loc[1]))
            z_cur_surf = self.tube_surface_z()
            if radial <= 0.0155 and float(loc[2]) <= max(z_cur_surf + 0.001, 0.004):
                self.tube_liquid_ml += sn["ml"]
                if radial < reaction_vfx.TUBE_R_INNER:
                    loc[2] = z_cur_surf
                    self._stream_contact = {**sn, "pos": p_tube + r_tube.apply(loc)}
                if self.last_ripple_age_s is None or self.last_ripple_age_s >= 0.14:
                    self.last_ripple_age_s = 0.0
            elif float(sn["pos"][2]) <= table_z + 0.002:
                self.spilled_ml += sn["ml"]
                self.solution_spilled_ml += sn["ml"]
                self.vfx.spills.land_liquid(sn, table_z)
            else:
                new_stream.append(sn)
        self._stream_nodes = new_stream

        if self.last_ripple_age_s is not None:
            self.last_ripple_age_s += dt
            if self.last_ripple_age_s > 1.30:
                self.last_ripple_age_s = None

        # 6. Reaction kinetics: triggered once Zn + (NH4)2MoO4 + first HCl drop are in ReactionTube
        if (
            self.drops_landed >= 1
            and self.tube_liquid_ml >= 10.0
            and self.zinc_in_tube >= 20
            and self.dissolved_fraction >= 0.90
        ):
            if not self.reaction_started:
                self.reaction_started = True
                self._record_event("reaction_started", tube_liquid_ml=round(self.tube_liquid_ml, 3), zinc_in_tube=self.zinc_in_tube)
            rate = 0.35 + 0.55 * self.acid_factor
            self.reaction_time_s += dt * rate

        self._sync_masses()

    def _sync_masses(self):
        # Update dynamic physical rigid-body contents mass
        zn_mass = self.zinc_in_cup * self.zinc_pellet_kg
        self.r.update_contents_mass("ZincCup", zn_mass, 0.015, 0.003)
        mo_mass = self.molybdate_beaker_ml * 0.001 + (self.SALT_MASS_KG if self.molybdate_beaker_ml > 0.1 else 0.0)
        self.r.update_contents_mass("MolybdateBeaker", mo_mass, 0.0226, 0.0031)
        self.r.update_contents_mass("HClDropperBottle", self.hcl_pipette_ml * 0.00105, 0.003, -0.045)
        tube_mass = self.tube_liquid_ml * 0.001 + self.zinc_in_tube * self.zinc_pellet_kg
        self.r.update_contents_mass("ReactionTube", tube_mass, 0.0112, 0.002)

    def tube_surface_z(self):
        displaced_ml = self.zinc_in_tube * self.zinc_pellet_kg / self.ZINC_DENSITY_KG_M3 * 1e6
        return reaction_vfx.tube_z_from_ml(self.tube_liquid_ml + displaced_ml)

    def sync_visuals(self):
        state = self.state()
        settled = []
        for pellet in self.zinc_settled:
            u = min(1.0, (self.r.steps - pellet["impact_step"]) / 50.0)
            travel = 1.0 - (1.0 - u) ** 3
            pos = (1.0 - travel) * pellet["impact"] + travel * pellet["slot"]
            pos[2] += 0.0007 * math.sin(math.pi * u) * (1.0 - u)
            settled.append({**pellet, "pos": pos})
        state["zinc_settled"] = settled
        if self._stream_contact is not None and len(self._stream_nodes) >= 2:
            hit = self._stream_contact
            state["pour_stream"].append({
                "pos": hit["pos"].tolist(),
                "vel": hit["vel"].tolist(),
                "rate_ml_s": hit["rate_ml_s"],
                "age_s": max(hit["age_s"], self._stream_nodes[0]["age_s"] + 1.0 / 480.0),
            })
        self.vfx.sync(state)

    def state(self):
        flight_z_kg = len(self.zinc_flight)
        flight_l_ml = sum(lp["ml"] for lp in self.liquid_flight)
        stream_ml = sum(sn["ml"] for sn in self._stream_nodes)
        total_moly_accounted = self.molybdate_beaker_ml + stream_ml + self.tube_liquid_ml + self.spilled_ml + flight_l_ml
        # Track overall volume conservation across beaker + pipette emitted + tube + spills
        expected_system_ml = self.INITIAL_MOLY_ML + self.hcl_emitted_ml
        volume_error_ml = total_moly_accounted - expected_system_ml
        return {
            "dissolved_fraction": float(self.dissolved_fraction),
            "stir_path_m": float(self.stir_path_m),
            "stir_complete": bool(self.stir_complete),
            "molybdate_beaker_ml": float(self.molybdate_beaker_ml),
            "zinc_in_cup": int(self.zinc_in_cup),
            "zinc_in_tube": int(self.zinc_in_tube),
            "spilled_zinc_count": int(self.spilled_zinc_count),
            "zinc_total_accounted": int(self.zinc_in_cup + self.zinc_in_tube + self.spilled_zinc_count + flight_z_kg),
            "hcl_bottle_ml": float(self.hcl_bottle_ml),
            "hcl_pipette_ml": float(self.hcl_pipette_ml),
            "hcl_emitted_ml": float(self.hcl_emitted_ml),
            "hcl_aspirated": bool(self.hcl_aspirated),
            "drops_discharged": int(self.drops_discharged),
            "drops_landed": int(self.drops_landed),
            "tube_liquid_ml": float(self.tube_liquid_ml),
            "tube_liquid_surface_local_m": self.tube_surface_z(),
            "zinc_corrosion_fraction": float(0.96 * (1.0 - math.exp(-self.reaction_time_s / 7.0)) * self.acid_factor),
            "spilled_ml": float(self.spilled_ml),
            "solution_spilled_ml": float(self.solution_spilled_ml),
            "volume_error_ml": float(volume_error_ml),
            "last_ripple_age_s": self.last_ripple_age_s,
            "acid_factor": float(self.acid_factor),
            "reaction_time_s": float(self.reaction_time_s),
            "reaction_started": bool(self.reaction_started),
            "zinc_cup_tilt_deg": float(self.zinc_cup_tilt_deg),
            "moly_beaker_tilt_deg": float(self.moly_beaker_tilt_deg),
            "moly_beaker_up_local": self.moly_beaker_up_local.tolist(),
            "zinc_flight": [{"id": p["id"], "pos": p["pos"].tolist(), "vel": p["vel"].tolist(), "quat": p["quat"], "proto": p["proto"]} for p in self.zinc_flight],
            "liquid_flight": [{"pos": p["pos"].tolist(), "vel": p["vel"].tolist(), "r": p["r"], "ml": p["ml"], "kind": p["kind"]} for p in self.liquid_flight],
            "pour_stream": [{"pos": n["pos"].tolist(), "vel": n["vel"].tolist(), "rate_ml_s": n["rate_ml_s"], "age_s": n["age_s"]} for n in self._stream_nodes],
            "pendant_drop": dict(self._pendant_drop),
            "bulb_squeeze_fraction": float(self._prev_squeeze_frac),
        }
