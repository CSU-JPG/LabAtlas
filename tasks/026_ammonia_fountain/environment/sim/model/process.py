"""Mass-conservative process model for the Colorless Ammonia Fountain experiment."""

import heapq
import math
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdShade

from . import beaker_liquid, preparation, reaction_vfx


def _rot(q_wxyz):
    return Rotation.from_quat(np.roll(np.asarray(q_wxyz, dtype=float), -1))


def _clip(v, lo, hi):
    return float(max(lo, min(hi, v)))


class ProcessModel:
    """Real-physics-triggered stopcock valve opening, initiator squeeze, and colorless NH3 vacuum fountain."""

    INITIAL_BEAKER_ML = 255.0
    FLASK_CAPACITY_ML = 425.0
    EFFECTIVE_SUCTION_PA = 36_500.0
    EFFECTIVE_GAS_COMPRESSION_PA = 34_000.0
    NOZZLE_DISCHARGE_COEFF = .87
    WATER_DENSITY = 998.0
    SIPHON_RISE_S = 6.20

    def __init__(self, runtime):
        self.r = runtime
        self.squeeze_min = runtime.meta["configuration"]["task"]["acceptance"]["initiator_squeeze_min"]
        apparatus = runtime.meta["objects"]["AmmoniaApparatus"]
        self.vfx = reaction_vfx.ReactionVFX(
            runtime.stage, apparatus["siphon_points_local"],
        )
        self.initiator_tip = np.asarray(apparatus["initiator_tip_local_m"], dtype=float)
        self.nozzle_tip = np.array([0.0, 0.0, reaction_vfx.NOZZLE_TIP_Z])
        self.apparatus_origin = np.asarray(apparatus["home_position_m"], dtype=float)
        self.events = []

        self.beaker_ml = self.INITIAL_BEAKER_ML
        self.beaker_ripple_age_s = None
        self.spilled_ml = 0.0
        self.beaker_up = np.array([0.,0.,1.])
        material = UsdShade.MaterialBindingAPI(self.vfx.beaker_mesh.GetPrim()).ComputeBoundMaterial()[0]
        beaker_home = np.asarray(runtime.meta["objects"]["WaterBeaker"]["home_position_m"])
        self.spill = beaker_liquid.Spill(runtime.stage, beaker_home, material)

        # Stopcock & Initiator state
        self.stopcock_angle_deg = 0.0
        self.max_stopcock_deg = 0.0
        self.stopcock_open = False
        self.initiator_squeeze_fraction = 0.0
        self.max_initiator_squeeze = 0.0
        self.initiator_triggered = False
        self.initiator_spray = []

        # Fountain eruption state
        self.fountain_started = False
        self.fountain_active = False
        self.fountain_time_s = 0.0
        self.siphon_progress = 0.0
        self.jet_power = 0.0
        self.jet_speed_mps = 0.0
        self.flow_rate_ml_s = 0.0
        self.jet_apex_z = reaction_vfx.NOZZLE_TIP_Z
        self.dome_impact = 0.0
        self.cascade_sweep = 0.0
        self.drain_sweep = 0.0
        self.flask_ml = 0.0
        self.airborne_ml = 0.0
        self._returns = []
        self.return_flow_ml_s = 0.0
        self.jet_rise_s = 0.0
        self._siphon_drawn_ml = 0.0
        self._rng = np.random.default_rng(39)

        self._sync_masses()
        self.sync_visuals()

    def _record_event(self, kind, **data):
        self.events.append({"time_s": round(self.r.steps / 240.0, 4), "event": kind, **data})

    def _body(self, frame, name):
        idx = self.r.body_index[name]
        return (
            np.asarray(frame[0][idx], dtype=float),
            _rot(frame[1][idx]),
            np.asarray(frame[2][idx], dtype=float),
        )

    def _initiator_squeeze(self, frame):
        _, rotation, _ = self._body(frame, "FountainStopper")
        left, _, _ = self._body(frame, "InitiatorBulbLeft")
        right, _, _ = self._body(frame, "InitiatorBulbRight")
        dx = float(rotation.inv().apply(left-right)[0])
        return _clip(dx / .0085, 0.0, 1.0)

    def update(self, dt):
        frame = self.r._frame_body_arrays()
        p_beak, r_beak, v_beak = self._body(frame, "WaterBeaker")
        self.beaker_up = r_beak.inv().apply([0.,0.,1.])
        _, r_sc, _ = self._body(frame, "StopcockHandle")

        # 1. Stopcock opening angle around world Y axis
        fwd = r_sc.apply([0.0, 0.0, 1.0])
        ang_rad = math.atan2(float(fwd[0]), float(fwd[2]))
        self.stopcock_angle_deg = float(math.degrees(ang_rad))
        self.max_stopcock_deg = max(self.max_stopcock_deg, abs(self.stopcock_angle_deg))
        was_open = self.stopcock_open
        self.stopcock_open = abs(self.stopcock_angle_deg) >= 78.0
        if self.stopcock_open and not was_open:
            self._record_event("stopcock_opened", angle_deg=round(abs(self.stopcock_angle_deg), 2))
        can_flow = self.stopcock_open and self.r.preparation.ready_to_fountain

        # 2. Initiator bulb squeeze -> fine clear water droplets into NH3 flask
        self.initiator_squeeze_fraction = self._initiator_squeeze(frame)
        self.max_initiator_squeeze = max(self.max_initiator_squeeze, self.initiator_squeeze_fraction)
        if (can_flow and not self.initiator_triggered and self.initiator_squeeze_fraction >= self.squeeze_min
                and self.r.preparation.grasped("InitiatorBulb")):
            self.initiator_triggered = True
            stop, rotation, _ = self._body(frame, "FountainStopper")
            base = stop - self.apparatus_origin
            z_seat = np.array([0.0, 0.0, preparation.FOUNTAIN_STOPPER_Z])
            self.initiator_tip = base + rotation.apply(self.initiator_tip - z_seat)
            self.nozzle_tip = base + rotation.apply(self.nozzle_tip - z_seat)
            self._record_event("initiator_squeezed", squeeze_fraction=round(self.max_initiator_squeeze, 3))
            for k in range(20):
                self.initiator_spray.append({
                    "pos": [
                        float(self.initiator_tip[0] + self._rng.normal(0.0, 0.00016)),
                        float(self.initiator_tip[1] + self._rng.normal(0.0, 0.00016)),
                        float(self.initiator_tip[2] + 0.0005),
                    ],
                    "vz": float(self._rng.uniform(0.58, 0.79)),
                    "vx": float(self._rng.normal(0.0, 0.015)),
                    "vy": float(self._rng.normal(0.0, 0.015)),
                    "r": float(self._rng.uniform(0.00028, 0.00046)),
                    "age": -0.011 * k,
                })

        kept_init = []
        for s in self.initiator_spray:
            s["age"] += dt
            if s["age"] >= 0.0:
                s["pos"][0] += s["vx"] * dt
                s["pos"][1] += s["vy"] * dt
                s["pos"][2] += s["vz"] * dt
                s["vz"] -= 9.81 * dt
            if s["age"] < 0.24 and (s["age"] < 0 or s["pos"][2] > self.initiator_tip[2]):
                kept_init.append(s)
        self.initiator_spray = kept_init

        # 3. Vacuum onset & siphon rise -> fountain eruption
        if self.initiator_triggered and not self.fountain_started:
            self.fountain_started = True
            self.fountain_active = True
            self._record_event("ammonia_dissolution_vacuum_onset")

        if self.fountain_started and can_flow:
            self.fountain_time_s += dt
            t_f = self.fountain_time_s
            siphon_rise_dur = self.SIPHON_RISE_S

            if t_f <= siphon_rise_dur:
                self.fountain_active = True
                u = t_f / siphon_rise_dur
                self.siphon_progress = u * u * (3.0 - 2.0 * u)
                target_siphon_ml = 1.65 * self.siphon_progress
                dm_s = max(0.0, target_siphon_ml - self._siphon_drawn_ml)
                self._siphon_drawn_ml += dm_s
                self.beaker_ml -= dm_s
                self.jet_power = 0.0
                self.jet_apex_z = reaction_vfx.NOZZLE_TIP_Z
                self.dome_impact = 0.0
                self.cascade_sweep = 0.0
                self.drain_sweep = 0.0
            else:
                tf_jet = t_f - siphon_rise_dur
                self.siphon_progress = 1.0
                # Lumped pressure balance. Effective suction and gas compression
                # are calibrated to the demonstration, not a chemical equilibrium solve.
                admitted = self.flask_ml + self.airborne_ml
                gas_compression = self.EFFECTIVE_GAS_COMPRESSION_PA * admitted / (self.FLASK_CAPACITY_ML - admitted)
                reservoir_z = p_beak[2] + beaker_liquid.surface_height(self.beaker_up,self.beaker_ml)
                lift_from_reservoir = self.apparatus_origin[2] + self.nozzle_tip[2] - reservoir_z
                head_pressure = self.WATER_DENSITY * 9.81 * max(0.0, lift_from_reservoir)
                jet_cap = reaction_vfx.FLASK_ZC + reaction_vfx.FLASK_RI - .00085
                lift = max(0.,jet_cap-self.nozzle_tip[2])
                impact_head = self.WATER_DENSITY * 9.81 * lift / self.NOZZLE_DISCHARGE_COEFF**2
                rising = _clip(tf_jet/1.55,0.,1.)
                surge = _clip((tf_jet-1.20)/1.5,0.,1.)
                suction = (head_pressure + 1.16*impact_head*rising
                           + (self.EFFECTIVE_SUCTION_PA-head_pressure-1.16*impact_head)
                             * surge**2*(3.-2.*surge))
                net_pressure = max(0.0, suction-gas_compression-head_pressure)

                self.jet_speed_mps = self.NOZZLE_DISCHARGE_COEFF * math.sqrt(
                    2.0 * net_pressure / self.WATER_DENSITY)
                self.flow_rate_ml_s = math.pi * reaction_vfx.NOZZLE_BORE_RADIUS**2 * self.jet_speed_mps * 1e6
                dm = min(self.beaker_ml, self.flow_rate_ml_s * dt)
                self.beaker_ml -= dm

                head = self.jet_speed_mps**2 / (2.0 * 9.81)
                crest_lift = min(lift, head)
                self.jet_apex_z = self.nozzle_tip[2] + crest_lift
                self.jet_power = min(1.0, self.jet_speed_mps / 7.2)
                level_z = reaction_vfx.flask_z_from_ml(self.flask_ml)
                through_water = level_z >= self.nozzle_tip[2]
                impact_speed = math.sqrt(max(0.0, self.jet_speed_mps**2 - 2.0 * 9.81 * lift))
                self.dome_impact = 0.0 if through_water else min(1.0, impact_speed / 6.5)
                self.jet_rise_s = 2.0 * crest_lift / max(.001, self.jet_speed_mps + impact_speed)

                landed = 0.0
                if dm > 0.0:
                    if through_water:
                        landed = dm
                    else:
                        fall_s = math.sqrt(2.0 * max(0., self.jet_apex_z - level_z) / 9.81)
                        wall_share = .50 * min(1., 3.2 * self.dome_impact)
                        arrival = t_f + self.jet_rise_s + fall_s
                        heapq.heappush(self._returns, (arrival, dm * (1.0 - wall_share)))
                        if wall_share:
                            heapq.heappush(self._returns, (arrival + .22 + .8 * fall_s, dm * wall_share))
                        self.airborne_ml += dm
                while self._returns and self._returns[0][0] <= t_f:
                    _, returned = heapq.heappop(self._returns)
                    self.airborne_ml -= returned
                    landed += returned
                if landed > 0.0 and not self.flask_ml:
                    self._record_event("fountain_first_return")
                self.flask_ml += landed
                self.return_flow_ml_s += min(1., dt / .08) * (landed / dt - self.return_flow_ml_s)

                if self.dome_impact > .025:
                    self.cascade_sweep = min(1.0, self.cascade_sweep + 1.5 * dt)
                    self.drain_sweep = max(0.0, self.drain_sweep - 3.0 * dt)
                elif self.cascade_sweep > 0.0:
                    self.drain_sweep = min(1.0, self.drain_sweep + 1.0 * dt)
                self.fountain_active = self.jet_speed_mps > .04 or (
                    self.cascade_sweep > 0.0 and self.drain_sweep < 1.0)

                if tf_jet - dt <= 0.0:
                    self._record_event("fountain_jet_eruption_started")
        elif self.fountain_started:
            self.fountain_active = False
            self.flow_rate_ml_s = self.jet_speed_mps = self.jet_power = 0.0
            self.dome_impact = self.return_flow_ml_s = 0.0

        # Update beaker ripple age
        if self.beaker_ripple_age_s is not None:
            self.beaker_ripple_age_s += dt
            if self.beaker_ripple_age_s > 1.4:
                self.beaker_ripple_age_s = None

        w_beak = frame[3][self.r.body_index["WaterBeaker"]]
        spill = self.spill.advance(dt, p_beak, r_beak, v_beak, w_beak, self.beaker_ml)
        self.beaker_ml -= spill
        self.spilled_ml += spill

        self._sync_masses()

    def _sync_masses(self):
        self.r.update_contents_mass("WaterBeaker", self.beaker_ml * 1e-3, 0.0345, 0.0042)

    def sync_visuals(self):
        if getattr(self, "_last_sync_step", -1) == self.r.steps:
            return
        self._last_sync_step = self.r.steps
        siphon = self.r.preparation.siphon_points
        if siphon is not None and siphon is not self.vfx.siphon_pts:
            self.vfx.set_siphon_path(siphon)
        self.spill.sync()
        self.vfx.sync({
            "sim_time_s": self.r.steps / 240.0,
            "beaker_ml": self.beaker_ml,
            "beaker_up": self.beaker_up,
            "beaker_ripple_age_s": self.beaker_ripple_age_s,
            "initiator_squeeze_fraction": self.initiator_squeeze_fraction,
            "initiator_spray": self.initiator_spray,
            "fountain_started": self.fountain_started,
            "fountain_time_s": self.fountain_time_s,
            "siphon_progress": self.siphon_progress,
            "jet_power": self.jet_power,
            "jet_speed_mps": self.jet_speed_mps,
            "jet_rise_s": self.jet_rise_s,
            "jet_time_s": max(0., self.fountain_time_s - self.SIPHON_RISE_S),
            "return_flow_ml_s": self.return_flow_ml_s,
            "jet_apex_z": self.jet_apex_z,
            "nozzle_tip": self.nozzle_tip,
            "dome_impact": self.dome_impact,
            "cascade_sweep": self.cascade_sweep,
            "drain_sweep": self.drain_sweep,
            "flask_ml": self.flask_ml,
        })

    def state(self):
        total = self.beaker_ml + self.flask_ml + self.airborne_ml + self._siphon_drawn_ml + self.spilled_ml
        return {
            "initial_total_ml": self.INITIAL_BEAKER_ML,
            "beaker_ml": round(self.beaker_ml, 4),
            "flask_ml": round(self.flask_ml, 4),
            "airborne_ml": round(max(0., self.airborne_ml), 4),
            "return_flow_ml_s": round(self.return_flow_ml_s, 4),
            "siphon_drawn_ml": round(self._siphon_drawn_ml, 4),
            "spilled_ml": round(self.spilled_ml, 4),
            "table_spill_ml": round(sum(ml for _,ml in self.spill.puddles.values()),4),
            "off_table_spill_ml": round(self.spill.off_table_ml,4),
            "spill_in_flight_ml": round(sum(ml for _,_,ml in self.spill.air),4),
            "volume_error_ml": total - self.INITIAL_BEAKER_ML,
            "stopcock_angle_deg": round(self.stopcock_angle_deg, 2),
            "max_stopcock_deg": round(self.max_stopcock_deg, 2),
            "stopcock_open": bool(self.stopcock_open),
            "initiator_squeeze_fraction": round(self.initiator_squeeze_fraction, 4),
            "max_initiator_squeeze": round(self.max_initiator_squeeze, 4),
            "initiator_triggered": bool(self.initiator_triggered),
            "initiator_spray_active": bool(self.initiator_spray),
            "fountain_started": bool(self.fountain_started),
            "fountain_active": bool(self.fountain_active),
            "fountain_time_s": round(self.fountain_time_s, 3),
            "siphon_progress": round(self.siphon_progress, 4),
            "jet_power": round(self.jet_power, 4),
            "jet_speed_mps": round(self.jet_speed_mps, 4),
            "flow_rate_ml_s": round(self.flow_rate_ml_s, 3),
            "dome_impact": round(self.dome_impact, 4),
            "cascade_sweep": round(self.cascade_sweep, 4),
            "flask_level_z_m": round(reaction_vfx.flask_z_from_ml(self.flask_ml), 5),
        }
