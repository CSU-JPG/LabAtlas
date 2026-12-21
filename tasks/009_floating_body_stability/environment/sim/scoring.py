"""Accumulate independent floating-body observations and required reading dependencies."""

from collections import deque
from pathlib import Path

from model.detents import detent_state
from model.support import trim_probe_contact
from model.reading import Reading, upward_hand_loads
from simbench.config.task_config import load_task_config


READINGS = {
    "high_center": (0.211, 0.0),
    "high_right": (0.211, 0.030),
    "low_right": (0.100, 0.030),
    "low_center": (0.100, 0.0),
}


class Scoring:
    steps = ("afloat", "trim_verified", "high_center", "high_right",
             "low_seated", "low_right", "low_center")

    def __init__(self, tracks, water, hull, mass):
        self.tracks = {round(track["height_m"], 4): track for track in tracks}
        self.water = water
        self.width, self.length, _ = hull
        self.weight = mass * 9.81
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.weight_error_n = task.relative_tolerance_for(self.weight)
        self.target_displacement_m = 0.030
        self.mark_error_m = task.relative_tolerance_for(self.target_displacement_m)

        self.loads = deque(maxlen=12)
        self.support_seen = False
        self.water_entered = False
        self.release_ticks = 0
        self.trim_directions = {-1: 0, 1: 0}
        self.trim_origin = None
        self.readings = {name: Reading() for name in READINGS}
        self.done = {}
        self.latest = {name: {} for name in self.steps}
        self.best_low_seat = None
        self.low_center_candidate = None

    def update(self, row):
        x, _, z = row["shaft_m"]
        float_free = row["afloat"] and not (
            row["left_equipment"] or row["right_equipment"]
        )
        clear = row["left_clear"] and row["right_clear"]
        detail = {
            "time_s": row["time_s"],
            "shaft_x_mm": x * 1000,
            "shaft_height_mm": z * 1000,
        }

        if "afloat" not in self.done:
            self._update_afloat(row, float_free, detail)
        if "trim_verified" not in self.done:
            self._update_trim(row, detail)
        if "low_seated" not in self.done and "high_right" in self.done:
            self._update_low_seat(row, x, z, detail)
        for name, (height, mark) in READINGS.items():
            if name not in self.done:
                self._update_reading(name, row, x, z, float_free, clear, height, mark, detail)
        if "low_center" not in self.done:
            self._finish_low_center()

    def _update_afloat(self, row, float_free, detail):
        heel = row["hull_rotation"][2]
        keel = row["hull_position_m"][2] - (
            abs(heel[0]) * self.width / 2 + abs(heel[1]) * self.length / 2
        )
        self.loads.append(tuple(upward_hand_loads(row).values()))
        means = [sum(column) / len(self.loads) for column in zip(*self.loads)]
        self.support_seen |= (
            len(self.loads) == 12 and keel > self.water
            and min(means) > 0.5 and sum(means) > 0.7 * self.weight
        )
        self.water_entered |= (
            self.support_seen and keel <= self.water and min(means) > 0.25
        )
        force = row["water_force_N"][2]
        detail.update(
            initial_support=self.support_seen,
            supported_at_entry=self.water_entered,
            water_vertical_N=force,
        )
        released = (
            self.water_entered and float_free
            and abs(force - self.weight) <= self.weight_error_n + 1e-12
        )
        self.release_ticks = self.release_ticks + 1 if released else 0
        self.latest["afloat"] = dict(detail)
        if self.release_ticks >= 12:
            self.done["afloat"] = dict(detail, stable_ticks=self.release_ticks)

    def _update_trim(self, row, detail):
        trim_x = row["trim_position_hull_m"][0]
        if abs(trim_x) > 0.002 or (
            self.trim_origin is not None and abs(trim_x - self.trim_origin) > 0.0005
        ):
            self.trim_directions = {-1: 0, 1: 0}
            self.trim_origin = None
        else:
            for side, other in (("right", "left"), ("left", "right")):
                touched, impulse = trim_probe_contact(row, side)
                if (
                    touched and row.get(f"{other}_support", False)
                    and abs(impulse * 120) >= 0.10
                ):
                    if self.trim_origin is None:
                        self.trim_origin = trim_x
                    self.trim_directions[1 if impulse > 0 else -1] += 1
        evidence = dict(detail, trim_x_mm=trim_x * 1000,
                        checks=[self.trim_directions[-1], self.trim_directions[1]])
        self.latest["trim_verified"] = evidence
        if min(self.trim_directions.values()) >= 3:
            self.done["trim_verified"] = evidence

    def _update_low_seat(self, row, x, z, detail):
        high_mark = self.done["high_right"]["shaft_x_mm"] / 1000
        seated, _ = detent_state(row, self.tracks[0.100])
        at_target = (
            abs(x - self.target_displacement_m) <= self.mark_error_m + 1e-12
            and abs(z - 0.100) <= 0.0051
        )
        low_error = max(abs(x - self.target_displacement_m), abs(x - high_mark))
        evidence = dict(
            detail,
            seated=bool(seated),
            same_mark_error_mm=low_error * 1000,
            measured_high_mark_mm=high_mark * 1000,
        )
        passed = bool(
            seated and at_target
            and low_error <= self.mark_error_m + 1e-12
        )
        rank = (not seated, abs(z - 0.100) > 0.0051, low_error)
        if self.best_low_seat is None or rank < self.best_low_seat[0]:
            self.best_low_seat = rank, evidence
        self.latest["low_seated"] = dict(
            evidence, closest_low_seat=self.best_low_seat[1]
        )
        if passed:
            self.done["low_seated"] = evidence

    def _update_reading(self, name, row, x, z, float_free, clear, height, mark, detail):
        seated, _ = detent_state(row, self.tracks[round(height, 4)])
        at_target = (
            abs(x - mark) <= (self.mark_error_m if mark else 0.002) + 1e-12
            and abs(z - height) <= 0.0051
        )
        high_mark = (
            self.done["high_right"]["shaft_x_mm"] / 1000
            if "high_right" in self.done else None
        )
        has_mark_reference = name != "low_right" or high_mark is not None
        same_mark = (
            name != "low_right"
            or high_mark is not None and abs(x - high_mark) <= self.mark_error_m + 1e-12
        )
        eligible = float_free and clear and at_target and has_mark_reference and same_mark
        angle = self.readings[name].update(row, eligible, seated)

        evidence = dict(
            detail,
            pointer_deg=row["pointer_deg"],
            settled=angle is not None,
        )
        if name == "low_right" and high_mark is not None:
            evidence["same_mark_error_mm"] = abs(x - high_mark) * 1000
        self.latest[name] = evidence
        if angle is None:
            return

        evidence["pointer_deg"] = angle
        if name != "low_center":
            if mark or abs(angle) <= 0.5:
                self.done[name] = evidence
                self.readings[name].window.clear()
            return

        if abs(angle) <= 0.5:
            self.low_center_candidate = evidence
            self._finish_low_center()

    def _finish_low_center(self):
        evidence = self.low_center_candidate
        if evidence is None:
            return
        required = ("high_center", "high_right", "low_right")
        if not all(name in self.done for name in required):
            self.latest["low_center"] = dict(
                evidence, comparison={"status": "blocked"}
            )
            return

        offsets = {
            "high": (
                self.done["high_right"]["shaft_x_mm"]
                - self.done["high_center"]["shaft_x_mm"]
            ),
            "low": (
                self.done["low_right"]["shaft_x_mm"]
                - evidence["shaft_x_mm"]
            ),
        }
        match = abs(offsets["high"] - offsets["low"]) <= (
            self.mark_error_m * 1000 + 1e-9
        )
        comparison = {
            "status": "passed" if match else "failed",
            "offset_from_own_center_mm": offsets,
        }
        self.latest["low_center"] = dict(evidence, comparison=comparison)
        if match:
            self.done["low_center"] = dict(
                evidence,
                comparison=comparison,
                pointer_change_at_30_mm_deg={
                    "high": (
                        self.done["high_right"]["pointer_deg"]
                        - self.done["high_center"]["pointer_deg"]
                    ),
                    "low": (
                        self.done["low_right"]["pointer_deg"]
                        - evidence["pointer_deg"]
                    ),
                },
            )
            self.readings["low_center"].window.clear()

    def result(self):
        checks = {}
        for name in self.steps:
            passed = name in self.done
            evidence = self.done.get(name, self.latest[name])
            checks[name] = {
                "passed": passed,
                "evidence": {**evidence, "status": "passed" if passed else "failed"},
            }
        return {
            "success": len(self.done) == len(self.steps),
            "scoring_checks": checks,
        }
