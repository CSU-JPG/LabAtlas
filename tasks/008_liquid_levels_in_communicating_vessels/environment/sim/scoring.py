"""Score observed hydrostatic levels and physical handling of the apparatus."""

import math
from pathlib import Path

import numpy as np

from model.scene import CATCH_PATH, FILL_PATH, HANDS, VALVE_PATH
from simbench.config.task_config import load_task_config

IDS = ("position_receiver", "fill_vessels", "return_pour_beaker", "observe_upper",
       "open_stopcock", "close_stopcock", "observe_lower")


class Checks:
    def __init__(self, runtime):
        self.r = runtime
        self.last_height = runtime.water.heights.copy()
        self.last_source = runtime.last["source"].copy()
        self.receiver_lifted = False
        self.source_moved = False
        self.before_drain_spill_ml = 0.
        self.ticks = dict.fromkeys(IDS, 0)
        self.completed = {}
        self.latest = {}
        process = runtime.config["process"]
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.dose_error_ml = task.relative_tolerance_for(process["dose_ml"])
        self.mark_error_m = task.relative_tolerance_for(process["lower_mark_m"] - runtime.geo["axis_z_m"])

    def observe(self, tick):
        r = self.r
        p, m, w = r.config["process"], r.last, r.water
        angle = float(np.degrees(m["valve_rad"]))
        heights = w.heights
        rate = float(np.max(np.abs(heights-self.last_height)) / r.dt)
        self.last_height = heights
        spread = float(np.ptp(heights))

        def touched(prim, window):
            return any(r.contacts.with_body(prim, root, window) for root in HANDS.values())

        closed = w.valve_aperture_m2 == 0.
        clear = all(point[1] < r.frame[1]-.31 for point, _ in m["hands"].values())
        receiver_aligned = m["receiver_catches"]
        levels_settled = (closed and clear and receiver_aligned and w.filled > 0.
                          and spread <= p["resting_spread_m"] and rate <= p["resting_rate_m_s"])
        spill_ml = float(w.spill * 1e6)
        if w.drained == 0.:
            self.before_drain_spill_ml = spill_ml
        self.receiver_lifted |= m["receiver"][2] - r.receiver_start[2] > .035 and touched(CATCH_PATH, 10)
        source = m["source"]
        offset = np.abs(source[:2] - r.tray_center[:2])
        inside_tray = np.all(offset + [.0315, .025] <= np.array([.0793, .0493]) - .001)
        source_height_ok = abs(source[2] - r.source_start[2]) < .004
        holding_source = touched(FILL_PATH, 18)
        self.source_moved |= holding_source and (not inside_tray or not source_height_ok)
        source_speed = float(np.linalg.norm(source - self.last_source) / r.dt)
        self.last_source = source.copy()
        source_parked = (self.source_moved and inside_tray and source_height_ok and m["source_rotation"][2, 2] > .98
                         and not holding_source and source_speed < .01)
        valve_contact = touched(VALVE_PATH, 15)
        mark_error = abs(float(np.mean(heights)) - p["lower_mark_m"])

        checks = {
            "position_receiver": (self.receiver_lifted and receiver_aligned and not touched(CATCH_PATH, 18), 0.),
            "fill_vessels": (closed and w.drained == 0. and receiver_aligned and spill_ml <= p["max_spill_ml"]
                             and abs(w.filled * 1e6 - p["dose_ml"]) <= self.dose_error_ml + 1e-12, 0.),
            "return_pour_beaker": (source_parked, .25),
            "observe_upper": (levels_settled and w.drained == 0., p["settle_s"]),
            "open_stopcock": (angle >= p["open_angle_deg"] and valve_contact and receiver_aligned, 0.),
            "close_stopcock": (closed and valve_contact and receiver_aligned and w.receiver * 1e6 > 15
                                and mark_error <= self.mark_error_m + 1e-12, 0.),
            "observe_lower": (levels_settled and w.receiver > 0., p["settle_s"]),
        }
        self.latest = dict(
            sim_time_s=tick / r.hz, height_above_manifold_mm=((heights-r.geo["axis_z_m"])*1000).tolist(),
            spread_mm=1000*spread, rate_mm_s=1000*rate, receiver_ml=float(w.receiver*1e6),
            added_ml=float(w.filled*1e6), spill_ml=spill_ml, valve_deg=angle,
            volume_balance_error_ml=float(w.balance_error_ml()),
            receiver_under_outlet=bool(receiver_aligned), hands_clear=bool(clear),
            source_speed_m_s=source_speed, source_parked=bool(source_parked),
            valve_aperture_m2=float(w.valve_aperture_m2),
        )
        for key, (valid, dwell) in checks.items():
            if key in self.completed and key != "observe_upper":
                continue
            self.ticks[key] = self.ticks[key] + 1 if valid else 0
            if self.ticks[key] >= max(1, math.ceil(dwell * r.hz)):
                self.completed[key] = self.latest | dict(status="passed", stable_s=self.ticks[key] / r.hz)

    def result(self):
        checks = {}
        for key in IDS:
            passed = key in self.completed
            evidence = self.completed[key].copy() if passed else self.latest | dict(
                status="failed" if self.latest else "blocked", stable_s=self.ticks[key]/self.r.hz)
            checks[key] = {"passed": passed, "evidence": evidence}
        if self.latest:
            checks["fill_vessels"]["evidence"]["pour_spill_ml"] = self.before_drain_spill_ml
            checks["open_stopcock"]["evidence"]["drain_interval_spill_ml"] = max(
                0., self.latest["spill_ml"] - self.before_drain_spill_ml)
        return {"success": len(self.completed) == len(IDS), "scoring_checks": checks}
