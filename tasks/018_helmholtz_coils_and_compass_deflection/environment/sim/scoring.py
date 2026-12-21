"""Accumulate each qualifying Helmholtz reading independently."""

import math
from pathlib import Path

import numpy as np

from simbench.workcell.native_session import HZ
from simbench.config.task_config import load_task_config


SIGNS = {
    "baseline": 0,
    "forward": 1,
    "center_off": 0,
    "reverse": -1,
    "final_off": 0,
}
OFF_TRIGGERS = {"center_off": "forward", "final_off": "reverse"}
DWELL_TICKS = math.ceil(1.1 * HZ)


class Checks:
    def __init__(self, coil):
        self.coil = coil
        self.current_a = coil.settings["current_a"]
        self.expected_deg = math.degrees(
            math.atan(coil.field_per_amp * self.current_a / coil.earth)
        )
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.selector_error_deg = task.relative_tolerance_for(23)
        self.current_error_a = task.relative_tolerance_for(self.current_a)
        self.needle_error_deg = task.relative_tolerance_for(self.expected_deg)
        self.streaks = {name: 0 for name in SIGNS}
        self.latest = {}
        self.done = {}
        self.powered = {}

    def observe(self, tick, position, speed, selector_deg, compass_up_z):
        current_a = self.coil.current
        current_ma = 1000 * current_a
        needle_deg = math.degrees(self.coil.theta)
        needle_speed_deg_s = math.degrees(self.coil.omega)
        offset = float(np.linalg.norm(position[:2]))
        height_error = float(position[2]) - 0.2494
        measurement = {
            "sim_time_s": tick / HZ,
            "horizontal_offset_mm": 1000 * offset,
            "height_error_mm": 1000 * height_error,
            "compass_speed_mm_s": 1000 * speed,
            "compass_up_z": compass_up_z,
            "selector_deg": selector_deg,
            "current_ma": current_ma,
            "needle_deg": needle_deg,
            "needle_speed_deg_s": needle_speed_deg_s,
        }

        for name, sign in (("forward", 1), ("reverse", -1)):
            if name not in self.powered and (
                sign * selector_deg > 16 and sign * current_ma >= 0.3
            ):
                self.powered[name] = {
                    "sim_time_s": tick / HZ,
                    "selector_deg": selector_deg,
                    "current_ma": current_ma,
                }

        for name, sign in SIGNS.items():
            if name in self.done:
                continue

            selector_tolerance = self.selector_error_deg if sign else 3
            needle_tolerance = self.needle_error_deg if sign else 5
            current_ok = (
                abs(current_a - sign * self.current_a)
                <= self.current_error_a + 1e-12
                if sign
                else abs(current_a) < 0.0003
            )
            valid = (
                compass_up_z >= math.cos(math.radians(5))
                and offset <= 0.004
                and abs(height_error) <= 0.003
                and speed < 0.005
                and abs(needle_speed_deg_s) < 3
                and abs(selector_deg - sign * 23)
                <= selector_tolerance + 1e-12
                and current_ok
                and abs(needle_deg - sign * self.expected_deg)
                <= needle_tolerance + 1e-12
            )

            trigger_name = OFF_TRIGGERS.get(name)
            trigger = self.done.get(trigger_name) if trigger_name else None
            if name == "baseline":
                valid = valid and not self.powered
            elif name in ("center_off", "final_off"):
                valid = (
                    valid and trigger is not None
                    and tick / HZ > trigger["sim_time_s"]
                )
                if name == "center_off" and "reverse" in self.powered:
                    valid = valid and tick / HZ < self.powered["reverse"]["sim_time_s"]
            if name in ("forward", "reverse") and name in self.powered:
                powered_at = self.powered[name]
            else:
                powered_at = None

            self.streaks[name] = self.streaks[name] + 1 if valid else 0
            evidence = dict(
                measurement,
                stable_s=self.streaks[name] / HZ,
                status="failed",
            )
            if trigger is not None:
                evidence["after_powered"] = {
                    key: trigger[key]
                    for key in ("sim_time_s", "selector_deg", "current_ma")
                }
            if powered_at is not None:
                evidence["powered_at"] = powered_at
            self.latest[name] = evidence

            if self.streaks[name] >= DWELL_TICKS:
                self.done[name] = dict(evidence, status="passed")

    def result(self):
        checks = {}
        for name in SIGNS:
            passed = name in self.done
            evidence = self.done.get(name, self.latest.get(name, {}))
            checks[name] = {
                "passed": passed,
                "evidence": {
                    **evidence,
                    "status": "passed" if passed else "failed",
                },
            }
        return {
            "success": len(self.done) == len(SIGNS),
            "scoring_checks": checks,
        }
