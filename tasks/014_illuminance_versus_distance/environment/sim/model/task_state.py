"""Independent checks for the two illuminance measurements."""
from __future__ import annotations

import math
import numpy as np


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class TaskState:
    MILESTONES = (
        ("arrived_near_with_meter", 10),
        ("placed_near_released", 30),
        ("near_shielded_and_steady", 40),
        ("lifted_meter_arrived_far", 60),
        ("placed_far_same_pose_released", 90),
        ("far_shielded_and_unoccluded", 100),
    )

    def __init__(self, cfg: dict):
        self.cfg = cfg
        lay = cfg["layout"]
        self.docks = {k: np.asarray(v, dtype=float) for k, v in cfg["docks"].items()}
        self.near_seat = np.asarray(lay["near_seat_world_m"], dtype=float)
        self.far_seat = np.asarray(lay["far_seat_world_m"], dtype=float)
        self.lamp_pos = np.asarray(lay["lamp_filament_world_m"], dtype=float)
        self.near_dist_m = float(lay["near_marked_distance_m"])
        self.far_dist_m = float(lay["far_marked_distance_m"])
        self.settle_hold_s = float(cfg["photometry"]["settle_hold_s"])
        self.stability_band_lx = float(cfg["photometry"]["reading_stability_band_lx"])
        self.expected_lamp_w = float(cfg["photometry"]["lamp_power_w"])
        self.expected_bg_lx = float(cfg["photometry"]["background_illuminance_lx"])
        self.closed_min_frac = float(lay["curtain"]["closed_min_frac"])

        self.events: dict[str, dict] = {}
        self.last: dict | None = None

        self._hold_since: dict[int, float] = {}
        self._reading_windows = {2: [], 5: []}
        self._near_open_lux_samples: list[float] = []
        self._far_open_lux_samples: list[float] = []

        self.closed_curtain_at_near = False
        self.reopened_curtain = False
        self.regrasped_from_near = False
        self.lifted_clear_near = False

        self.near_sensor_z_m: float | None = None
        self.near_sensor_normal: np.ndarray | None = None

        # Experimental record (NOT counted in action score)
        self.experimental_record: dict = {
            "lamp_power_w": self.expected_lamp_w,
            "dark_tunnel_baseline_lx": self.expected_bg_lx,
            "near_marked_distance_m": self.near_dist_m,
            "far_marked_distance_m": self.far_dist_m,
            "near_unshielded_open_lux": None,
            "near_measured_lux": None,
            "near_curtain_closure_frac": None,
            "far_unshielded_open_lux": None,
            "far_measured_lux": None,
            "far_curtain_closure_frac": None,
            "net_lamp_lux_near": None,
            "net_lamp_lux_far": None,
            "net_ratio_near_over_far": None,
            "raw_ratio_near_over_far": None,
            "note": "Experimental observations and RTX photometric readings are recorded but do not affect the action score.",
        }

    def _continuous_hold(self, idx: int, cond: bool, t: float, duration: float) -> bool:
        if not cond:
            self._hold_since.pop(idx, None)
            return False
        return t - self._hold_since.setdefault(idx, t) >= duration

    def _at_dock(self, base_xyyaw, dock_name: str, xy_tol: float = 0.055, yaw_tol: float = 0.085) -> bool:
        d = self.docks[dock_name]
        b = np.asarray(base_xyyaw, dtype=float)
        return bool(np.hypot(b[0] - d[0], b[1] - d[1]) <= xy_tol and abs(_wrap(b[2] - d[2])) <= yaw_tol)

    def _base_steady(self, s: dict) -> bool:
        return bool(s["base_speed"] <= 0.015 and s["base_yaw_rate"] <= 0.045)

    def _meter_in_station(self, s: dict, seat: np.ndarray, holder_contact_key: str) -> tuple[bool, float, float]:
        p = np.asarray(s["meter_xyz"], dtype=float)
        sn = np.asarray(s["sensor_normal"], dtype=float)
        spos = np.asarray(s["sensor_xyz"], dtype=float)
        to_lamp = self.lamp_pos - spos
        to_lamp /= max(1e-9, float(np.linalg.norm(to_lamp)))
        aim_cos = float(np.clip(np.dot(sn, to_lamp), -1.0, 1.0))
        aim_deg = math.degrees(math.acos(aim_cos))

        xy_err = float(np.hypot(p[0] - seat[0], p[1] - seat[1]))
        z_err = abs(float(p[2] - seat[2]))
        ok = bool(
            xy_err <= 0.014
            and z_err <= 0.005
            and s["meter_tilt_deg"] <= 4.5
            and aim_deg <= 6.5
            and s[holder_contact_key]
            and s["meter_speed"] <= 0.010
        )
        return ok, xy_err, aim_deg

    def _near_pose_error(self, sample):
        z_diff = abs(float(sample["sensor_xyz"][2]) - self.near_sensor_z_m)
        dot = np.dot(np.asarray(sample["sensor_normal"], dtype=float), self.near_sensor_normal)
        orient_diff_deg = math.degrees(math.acos(float(np.clip(dot, -1.0, 1.0))))
        return z_diff, orient_diff_deg

    def _record_milestone(self, idx: int, t: float, extra: dict) -> None:
        name, pct = self.MILESTONES[idx]
        self.events[name] = dict(step_index=idx + 1, progress_pct=pct, time_s=round(t, 4), **extra)
        self._hold_since.pop(idx, None)
        if idx in self._reading_windows:
            self._reading_windows[idx].clear()
        print(f"{name} at {t:.3f}s", flush=True)

    def update(self, sample: dict) -> None:
        self.last = sample
        t = float(sample["t"])
        predicates = (
            self._arrive_near, self._place_near, self._read_near,
            self._arrive_far, self._place_far, self._read_far,
        )
        for idx, predicate in enumerate(predicates):
            if self.MILESTONES[idx][0] not in self.events:
                predicate(sample, t)

    def _arrive_near(self, sample, t):
        cond = (
            sample["meter_held"]
            and self._at_dock(sample["base_xyyaw"], "near")
            and self._base_steady(sample)
        )
        if self._continuous_hold(0, cond, t, 0.35):
            self._record_milestone(0, t, {
                "base_xyyaw": [round(v, 4) for v in sample["base_xyyaw"]],
                "meter_held": True,
            })

    def _place_near(self, sample, t):
        seated, xy_err, aim_deg = self._meter_in_station(sample, self.near_seat, "near_holder_contact")
        cond = (
            seated
            and not sample["finger_meter_contact"]
            and self._at_dock(sample["base_xyyaw"], "near")
        )
        if self._continuous_hold(1, cond, t, 0.25):
            self._record_milestone(1, t, {
                "xy_error_mm": round(xy_err * 1000.0, 3),
                "aim_error_deg": round(aim_deg, 3),
                "sensor_z_m": round(float(sample["sensor_xyz"][2]), 5),
                "grip_width_mm": round(sample["right_grip_width"] * 1000.0, 2),
            })

    def _read_near(self, sample, t):
        seated, _, aim_deg = self._meter_in_station(sample, self.near_seat, "near_holder_contact")
        if seated and sample["full_curtain_open"] and not sample["arm_in_beam"] and not sample["finger_meter_contact"]:
            self._near_open_lux_samples.append(float(sample["displayed_lux"]))
        curtain_ok = bool(sample["full_curtain_closed"] and float(sample["curtain_closure_frac"]) >= self.closed_min_frac)
        cond = (
            seated
            and curtain_ok
            and not sample["finger_meter_contact"]
            and not sample["arm_in_beam"]
            and not sample["body_occludes_probe"]
            and self._at_dock(sample["base_xyyaw"], "near")
            and self._base_steady(sample)
        )
        if cond:
            self._reading_windows[2].append((t, float(sample["displayed_lux"])))
            cutoff = t - 1.0
            while len(self._reading_windows[2]) > 2 and self._reading_windows[2][0][0] < cutoff:
                self._reading_windows[2].pop(0)
        else:
            self._reading_windows[2].clear()

        if self._continuous_hold(2, cond, t, self.settle_hold_s):
            vals = [v for _, v in self._reading_windows[2]]
            span = (max(vals) - min(vals)) if vals else 999.0
            if span <= self.stability_band_lx:
                near_lux = float(round(float(np.mean(vals))))
                if near_lux <= self.expected_bg_lx + 10:
                    return
                self.near_sensor_z_m = float(sample["sensor_xyz"][2])
                self.near_sensor_normal = np.asarray(sample["sensor_normal"], dtype=float)
                if self._near_open_lux_samples:
                    self.experimental_record["near_unshielded_open_lux"] = round(float(np.mean(self._near_open_lux_samples[-24:])), 1)
                self.experimental_record["near_measured_lux"] = near_lux
                self.experimental_record["near_curtain_closure_frac"] = round(float(sample["curtain_closure_frac"]), 4)
                self.experimental_record["net_lamp_lux_near"] = round(max(0.0, near_lux - self.expected_bg_lx), 1)
                self._record_milestone(2, t, {
                    "full_curtain_closed": True,
                    "curtain_closure_frac": round(float(sample["curtain_closure_frac"]), 4),
                    "arm_in_beam": False,
                    "body_occludes_probe": False,
                    "aim_error_deg": round(aim_deg, 3),
                    "recorded_near_lux": near_lux,
                    "reading_span_lx": round(span, 2),
                })

    def _arrive_far(self, sample, t):
        self.closed_curtain_at_near |= bool(
            sample["full_curtain_closed"] and sample["near_holder_contact"]
            and self._at_dock(sample["base_xyyaw"], "near")
        )
        self.reopened_curtain |= self.closed_curtain_at_near and bool(sample["full_curtain_open"])
        if self.reopened_curtain and sample["meter_held"] and np.linalg.norm(np.asarray(sample["meter_xyz"])-self.near_seat) <= .03:
            self.regrasped_from_near = True
        if self.regrasped_from_near and sample["meter_held"] and not sample["near_holder_contact"]:
            self.lifted_clear_near |= sample["meter_xyz"][2] >= self.near_seat[2] + 0.042
        cond = (self.lifted_clear_near and sample["meter_held"] and
                self._at_dock(sample["base_xyyaw"], "far") and self._base_steady(sample))
        if self._continuous_hold(3, cond, t, .35):
            self._record_milestone(3,t,{"base_xyyaw":[round(v,4) for v in sample["base_xyyaw"]],
                                        "meter_held":True,"lifted_clear_near":True,
                                        "curtain_reopened":True})

    def _place_far(self, sample, t):
        if self.near_sensor_z_m is None:
            return
        seated, xy_err, aim_deg = self._meter_in_station(sample, self.far_seat, "far_holder_contact")
        z_diff, orient_diff_deg = self._near_pose_error(sample)
        cond = (
            seated
            and z_diff <= 0.005
            and orient_diff_deg <= 6.5
            and not sample["finger_meter_contact"]
            and self._at_dock(sample["base_xyyaw"], "far")
        )
        if self._continuous_hold(4, cond, t, 0.25):
            self._record_milestone(4, t, {
                "xy_error_mm": round(xy_err * 1000.0, 3),
                "aim_error_deg": round(aim_deg, 3),
                "sensor_z_diff_vs_near_mm": round(z_diff * 1000.0, 3),
                "orientation_diff_vs_near_deg": round(orient_diff_deg, 3),
                "grip_width_mm": round(sample["right_grip_width"] * 1000.0, 2),
            })

    def _read_far(self, sample, t):
        if self.near_sensor_z_m is None:
            return
        seated, _, aim_deg = self._meter_in_station(sample, self.far_seat, "far_holder_contact")
        z_diff, orient_diff_deg = self._near_pose_error(sample)
        if seated and sample["full_curtain_open"] and not sample["arm_in_beam"] and not sample["finger_meter_contact"]:
            self._far_open_lux_samples.append(float(sample["displayed_lux"]))
        curtain_ok = bool(sample["full_curtain_closed"] and float(sample["curtain_closure_frac"]) >= self.closed_min_frac)
        cond = (
            seated
            and curtain_ok
            and not sample["finger_meter_contact"]
            and not sample["arm_in_beam"]
            and not sample["body_occludes_probe"]
            and self._at_dock(sample["base_xyyaw"], "far")
            and self._base_steady(sample)
            and z_diff <= 0.005
            and orient_diff_deg <= 6.5
        )
        if cond:
            self._reading_windows[5].append((t, float(sample["displayed_lux"])))
            cutoff = t - 1.0
            while len(self._reading_windows[5]) > 2 and self._reading_windows[5][0][0] < cutoff:
                self._reading_windows[5].pop(0)
        else:
            self._reading_windows[5].clear()

        if self._continuous_hold(5, cond, t, self.settle_hold_s):
            vals = [v for _, v in self._reading_windows[5]]
            span = (max(vals) - min(vals)) if vals else 999.0
            if span <= self.stability_band_lx:
                far_lux = float(round(float(np.mean(vals))))
                near_lux = float(self.experimental_record["near_measured_lux"])
                net_near = max(0.0, near_lux - self.expected_bg_lx)
                net_far = max(0.0, far_lux - self.expected_bg_lx)
                if net_far <= 10:
                    return
                if self._far_open_lux_samples:
                    self.experimental_record["far_unshielded_open_lux"] = round(float(np.mean(self._far_open_lux_samples[-24:])), 1)
                self.experimental_record["far_measured_lux"] = far_lux
                self.experimental_record["far_curtain_closure_frac"] = round(float(sample["curtain_closure_frac"]), 4)
                self.experimental_record["net_lamp_lux_far"] = round(net_far, 1)
                self.experimental_record["raw_ratio_near_over_far"] = round(near_lux / max(1e-6, far_lux), 3)
                self.experimental_record["net_ratio_near_over_far"] = round(net_near / max(1e-6, net_far), 3)
                self._record_milestone(5, t, {
                    "full_curtain_closed": True,
                    "curtain_closure_frac": round(float(sample["curtain_closure_frac"]), 4),
                    "arm_in_beam": False,
                    "body_occludes_probe": False,
                    "aim_error_deg": round(aim_deg, 3),
                    "recorded_near_lux": near_lux,
                    "recorded_far_lux": far_lux,
                    "sensor_z_diff_vs_near_mm": round(z_diff * 1000.0, 3),
                    "orientation_diff_vs_near_deg": round(orient_diff_deg, 3),
                    "net_ratio_near_over_far": round(net_near / net_far, 3),
                    "reading_span_lx": round(span, 2),
                })
