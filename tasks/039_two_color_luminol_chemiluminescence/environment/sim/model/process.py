"""120 Hz physics-coupled chemistry, volumetric pouring, stirring and luminol kinetics."""
import math
import numpy as np

from .paths import FORMALIN, LUMINOL_VIAL, PEROXIDE, PREP, REACTOR, REACTOR_LIP_M, WATER
from .vfx import REACTOR_R_INNER, evaluate_reaction_kinetics, reactor_level

POUR_SPOUTS = {
    LUMINOL_VIAL: np.array([-0.0195, 0.0, 0.049]),
    PREP: np.array([-0.032, 0.0, 0.071]),
    WATER: np.array([-0.0142, 0.0, 0.188]),
    FORMALIN: np.array([-0.0142, 0.0, 0.188]),
    PEROXIDE: np.array([-0.0142, 0.0, 0.188]),
}
RECEIVER_OPENING = {
    PREP: (0.0235, 0.072),
    REACTOR: (REACTOR_R_INNER, REACTOR_LIP_M),
}
POUR_COLORS = {
    WATER: ((0.015, 0.012, 0.010), (3.8, 3.8, 3.8), 0.0020),
    FORMALIN: ((0.015, 0.012, 0.010), (3.8, 3.8, 3.8), 0.0014),
    PEROXIDE: ((0.015, 0.012, 0.010), (3.8, 3.8, 3.8), 0.0020),
    PREP: ((150.0, 620.0, 910.0), (0.08, 0.05, 0.03), 0.0025),
}

_CYL_STRIPS = (np.arange(48) + .5) * (2. / 48.) - 1.
_CYL_STRIP_WEIGHTS = np.sqrt(1. - _CYL_STRIPS**2)
_CYL_STRIP_WEIGHTS /= _CYL_STRIP_WEIGHTS.sum()


def _retained_ml(up, spout, radius, floor, rim):
    projected_slope = np.linalg.norm(up[:2])
    lip_h = float(np.dot(up, spout))
    strip_h = lip_h - radius * projected_slope * _CYL_STRIPS
    depth = rim - floor
    if abs(up[2]) < 1e-6:
        heights = np.where(strip_h >= 0, depth, 0.)
    else:
        cut = np.clip(strip_h / up[2] - floor, 0., depth)
        heights = cut if up[2] > 0 else depth - cut
    return math.pi * radius**2 * 1e6 * float(np.dot(_CYL_STRIP_WEIGHTS, heights))


class PreparationCupLoad:
    """Apply the measured fill to the physical cup, preserving its calibrated inertia per kg."""
    def __init__(self, process):
        from isaacsim.core.experimental.prims import RigidPrim

        self.body = RigidPrim(PREP)
        self.initial_mass = float(self.body.get_masses().numpy().item())
        self.initial_inertia = self.body.get_inertias().numpy().copy()
        self.dry_mass = self.initial_mass - process.prep_solids_g / 1000
        self.last_contents_g = process.prep_solids_g

    def sync(self, process):
        contents_g = process.prep_liquid_g + process.prep_solids_g
        if contents_g != self.last_contents_g:
            mass = self.dry_mass + contents_g / 1000
            self.body.set_masses(mass)
            self.body.set_inertias(self.initial_inertia * (mass / self.initial_mass))
            self.last_contents_g = contents_g


class ProcessEngine:
    def __init__(self, cfg, homes):
        self.cfg = cfg
        self.homes = {k: np.asarray(v, dtype=float) for k, v in homes.items()}
        p = cfg["process"]
        self.water_ml = float(p["water_ml"])
        self.formalin_ml = float(p["formalin_ml"])
        self.peroxide_ml = float(p["peroxide_ml"])
        self.luminol_poured_frac = 0.0
        self.luminol_added_frac = 0.0
        self.prep_ml = 0.0
        self.prep_liquid_g = 0.0
        self.prep_solids_g = sum(p[key] for key in ("naoh_g", "pyrogallol_g", "k2co3_g"))
        self.reactor_ml = float(p.get("reactor_initial_ml", 0.0))
        self.spilled_ml = 0.0
        self.received_ml = dict.fromkeys(("water", "formalin", "prep", "peroxide"), 0.0)
        self.spilled_by_transfer_ml = dict.fromkeys(self.received_ml, 0.0)
        self.dissolved_fraction = 0.0
        self.stir_on = False
        self.stir_angle = 0.0
        self.stir_toggles = 0
        self._stir_cooldown = 0.0
        self._stir_pressed = False
        self.reaction_started = False
        self.reaction_start_time = None
        self.reaction_origin_xy = None
        self.t_react = 0.0
        self.ripples = []
        self._last_ripple_t = -10.0
        self.sim_time = 0.0
        self.active_pour = None
        self.events = []

    def _log_event(self, kind, detail=None):
        self.events.append({"time_s": round(self.sim_time, 4), "event": kind, "detail": detail or {}})

    def _stream_landing(self, spout_world, target_path, target_pos, target_rot, velocity=None):
        r_open, h_rim = RECEIVER_OPENING[target_path]
        rim_center = target_pos + target_rot @ np.array([0.0, 0.0, h_rim])
        dz = spout_world[2] - rim_center[2]
        if dz < -0.005:
            return False, float(rim_center[2])
        velocity = np.zeros(3) if velocity is None else velocity
        def landed(z):
            dz = max(0., spout_world[2] - z)
            flight = (velocity[2] + math.sqrt(velocity[2]**2 + 19.62 * dz)) / 9.81
            return spout_world[:2] + velocity[:2] * flight
        if target_path == PREP:
            level = .0036 + self.prep_ml * 1e-6 / (math.pi * .0226**2)
            surface_z = float(target_pos[2] + level)
        else:
            surface_z = float(target_pos[2] + reactor_level(self.reactor_ml))
        inside = all(np.linalg.norm(landed(z) - rim_center[:2]) <= r_open
                     for z in (rim_center[2], surface_z))
        return inside, surface_z

    def _reactor_impact(self, spout, velocity, origin, rotation, *, amplitude, interval, oxidizer=False):
        surface_z = origin[2] + reactor_level(self.reactor_ml)
        if self.sim_time - self._last_ripple_t > interval:
            drop = max(0., spout[2] - surface_z)
            flight = (velocity[2] + math.sqrt(velocity[2]**2 + 19.62 * drop)) / 9.81
            hit = spout + velocity * flight + np.array([0., 0., -4.905 * flight**2])
            x, y = (rotation.T @ (hit - origin))[:2]
            if np.hypot(x, y) < REACTOR_R_INNER:
                self.ripples = [*self.ripples[-5:], (self.sim_time + flight, float(x), float(y), amplitude)]
                if oxidizer and self.reaction_origin_xy is None:
                    self.reaction_origin_xy = (float(x), float(y))
                self._last_ripple_t = self.sim_time
        return surface_z

    def step(self, dt, body_poses, contacts):
        self.sim_time += dt
        self._stir_cooldown = max(0.0, self._stir_cooldown - dt)

        # 1. Stirrer membrane contact toggle
        stir_force = contacts.force("StopControl", "/World/Robot/")
        if stir_force >= .15 and not self._stir_pressed:
            self._stir_pressed = True
            if self._stir_cooldown <= 0.0:
                self.stir_on = not self.stir_on
                self.stir_toggles += 1
                self._stir_cooldown = 1.2
                self._log_event("stirrer_toggle", {"on": self.stir_on, "force_n": round(stir_force, 3)})
        elif stir_force < .05:
            self._stir_pressed = False

        if self.stir_on:
            self.stir_angle = (self.stir_angle + 62.0 * dt) % math.tau
            prep_pos = body_poses[PREP][0]
            if (self.prep_ml >= 25.0 and self.luminol_added_frac >= self.cfg["acceptance"]["luminol_added_min_frac"]
                    and np.linalg.norm(prep_pos[:2] - self.homes[PREP][:2]) < .035):
                self.dissolved_fraction = min(1.0, self.dissolved_fraction + dt / float(self.cfg["process"]["stir_duration_s"]))

        # 3. Real tilt-driven pouring from measured vessel poses
        self.active_pour = None
        prep_pos, prep_rot = body_poses[PREP]
        rx_pos, rx_rot = body_poses[REACTOR]

        # 3a. LuminolVial -> PrepBeaker100
        lum_pos, lum_rot = body_poses[LUMINOL_VIAL]
        lum_tilt = math.degrees(math.acos(np.clip(lum_rot[2, 2], -1.0, 1.0)))
        if self.luminol_poured_frac < 1.0 and lum_tilt > 42.0:
            spout = lum_pos + lum_rot @ POUR_SPOUTS[LUMINOL_VIAL]
            inside, _ = self._stream_landing(spout, PREP, prep_pos, prep_rot)
            rate = dt / 1.4
            df = min(1.0 - self.luminol_poured_frac, rate)
            self.luminol_poured_frac += df
            if inside:
                self.luminol_added_frac += df
                self.prep_solids_g += df * self.cfg["process"]["luminol_g"]
            else:
                self.spilled_ml += 0.2 * df
            pts = [
                spout + np.array([0.002 * math.sin(9.0 * self.sim_time + k), 0.002 * math.cos(7.0 * self.sim_time + k), -0.012 * k])
                for k in range(1, 5)
            ]
            self.active_pour = {"kind": "solids", "particles": pts}

        # 3b. Liquid cylinders into the preparation and reaction vessels
        pours = [
            ("water", WATER, PREP, prep_pos, prep_rot, 11.0),
            ("formalin", FORMALIN, PREP, prep_pos, prep_rot, 8.0),
            ("prep", PREP, REACTOR, rx_pos, rx_rot, 24.0),
            ("peroxide", PEROXIDE, REACTOR, rx_pos, rx_rot, 11.0),
        ]
        for key, src, dst, dst_pos, dst_rot, rate_ml_s in pours:
            vol = getattr(self, f"{key}_ml")
            if vol <= 1e-8:
                continue
            s_pos, s_rot = body_poses[src]
            cavity = (.0226, .0036, .0712) if src == PREP else (.0105, .008, .1886)
            retained_ml = _retained_ml(s_rot[2], POUR_SPOUTS[src], *cavity)
            drainable_ml = vol - retained_ml
            if drainable_ml > 1e-8:
                spout = s_pos + s_rot @ POUR_SPOUTS[src]
                pour_dir = s_rot @ np.array([-1.0, 0.0, 0.0])
                pour_dir[2] = min(-0.02, pour_dir[2])
                v0 = 0.24 * pour_dir / max(1e-6, np.linalg.norm(pour_dir))
                inside, tz = self._stream_landing(spout, dst, dst_pos, dst_rot, v0)
                dv = min(drainable_ml, rate_ml_s * dt)
                setattr(self, f"{key}_ml", vol - dv)
                if src == PREP:
                    drained_fraction = dv / vol
                    self.prep_liquid_g *= 1.0 - drained_fraction
                    self.prep_solids_g *= 1.0 - drained_fraction * self.dissolved_fraction
                if inside:
                    self.received_ml[key] += dv
                    if dst == PREP:
                        self.prep_ml += dv
                        density = self.cfg["process"]["density_g_ml"][src.rsplit("/", 1)[-1]]
                        self.prep_liquid_g += dv * density
                    else:
                        self.reactor_ml += dv
                        tz = self._reactor_impact(spout, v0, rx_pos, rx_rot, amplitude=.00055, interval=.25, oxidizer=src == PEROXIDE)
                else:
                    self.spilled_ml += dv
                    self.spilled_by_transfer_ml[key] += dv
                abs_c, sca_c, _ = POUR_COLORS[src]
                rad = math.sqrt(dv / dt * 1e-6 / (math.pi * .24))
                self.active_pour = {
                    "kind": "liquid", "p0": spout, "v0": v0, "target_z": tz,
                    "abs": abs_c, "sca": sca_c, "radius": rad,
                }
                break

        # 4. Trigger two-color chemiluminescent clock reaction when H2O2 enters ReactionBeaker2000
        precursor_min = self.cfg["acceptance"]["prep_transferred_ml_min"]
        if not self.reaction_started and self.received_ml["prep"] >= precursor_min and self.received_ml["peroxide"] >= 3.0:
            self.reaction_started = True
            self.reaction_start_time = self.sim_time
            self._log_event("reaction_started", {"reactor_ml": round(self.reactor_ml, 2)})

        if self.reaction_started:
            self.t_react = self.sim_time - self.reaction_start_time

    def render_state(self):
        kin = evaluate_reaction_kinetics(self.t_react, self.cfg) if self.reaction_started else {
            "t_react": 0.0, "red_intensity": 0.0, "blue_intensity": 0.0,
            "switch_progress": 0.0, "decay_shift": 0.0, "foam_height_m": 0.0, "pool_stage": 0.0,
        }
        return {
            "sim_time": self.sim_time,
            "stir_on": self.stir_on,
            "stir_angle": self.stir_angle,
            "water_ml": self.water_ml,
            "formalin_ml": self.formalin_ml,
            "peroxide_ml": self.peroxide_ml,
            "luminol_poured_frac": self.luminol_poured_frac,
            "luminol_added_frac": self.luminol_added_frac,
            "dissolved_fraction": self.dissolved_fraction,
            "prep_ml": self.prep_ml,
            "reactor_ml": self.reactor_ml,
            "reaction_started": self.reaction_started,
            "reaction_origin_xy": self.reaction_origin_xy or (0., 0.),
            "ripples": tuple(self.ripples),
            "active_pour": self.active_pour,
            **kin,
        }
