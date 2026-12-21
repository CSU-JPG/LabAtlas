"""Score actual cuvette exchanges and the two acquisitions independently."""

import math

from simbench.workcell.native_session import HZ

CRITERIA = ("close_standard_lid", "measure_standard", "open_standard_lid", "return_standard",
            "insert_unknown", "close_unknown_lid", "measure_unknown", "open_unknown_lid", "return_unknown")
CLOSED_DEG = 2.
OPEN_DEG = 85.
DWELL_S = .30
PRESS_M = .0006
RELEASE_M = .0002


class Checks:
    def __init__(self, targets):
        self.targets = targets
        self.last_closed_sample = None
        self.samples_in_well = set()
        self.seen_readings = {}
        self.pending_readings = {}
        self.ticks = dict.fromkeys(CRITERIA, 0)
        self.completed = {}
        self.observed = {}

    @staticmethod
    def placement(cell, target, *, optical=True):
        x, y, z = cell["position_m"]
        radial = math.hypot(x - target[0], y - target[1])
        height = abs(z - target[2])
        yaw = cell["yaw_error_deg"]
        align = yaw if optical else min(yaw, abs(90 - yaw))
        valid = (radial <= .00065 and height <= .0008 and cell["tilt_deg"] <= 3
                 and align <= 3 and cell["speed_m_s"] < .005 and not cell["held"])
        return valid, {"radial_error_mm": radial * 1000, "height_error_mm": height * 1000,
                       "tilt_deg": cell["tilt_deg"], "alignment_error_deg": align,
                       "speed_mm_s": cell["speed_m_s"] * 1000, "held": cell["held"]}

    def _credit(self, step, valid, duration, tick, **evidence):
        self.ticks[step] = self.ticks[step] + 1 if valid else 0
        sample = dict(sim_time_s=tick / HZ, stable_s=self.ticks[step] / HZ, **evidence)
        self.observed[step] = sample
        if self.ticks[step] >= max(1, math.ceil(duration * HZ)):
            self.completed.setdefault(step, sample)

    def observe(self, tick, cells, lid, travel, process):
        opened, closed = lid <= -OPEN_DEG, abs(lid) <= CLOSED_DEG
        well = {sample: self.placement(cells[sample], self.targets["well"][sample])
                for sample in ("S2", "U")}
        for sample, (seated, _) in well.items():
            if seated:
                self.samples_in_well.add(sample)
                if closed:
                    self.last_closed_sample = sample

        for sample, name in (("S2", "standard"), ("U", "unknown")):
            seated, well_evidence = well[sample]
            racked, rack_evidence = self.placement(cells[sample], self.targets["recovery"][sample], optical=False)
            reading = process.readings.get(sample)
            if reading is not None and reading["completed_at_s"] != self.seen_readings.get(sample):
                self.seen_readings[sample] = reading["completed_at_s"]
                self.pending_readings[sample] = reading
            if not (closed and seated):
                self.pending_readings.pop(sample, None)
            common = dict(sample=sample, lid_deg=lid, button_travel_mm=travel * 1000.,
                          device_status=process.status, reading=reading)
            self._credit(f"close_{name}_lid", closed and seated, DWELL_S, tick, **common, **well_evidence)
            self._credit(f"measure_{name}", sample in self.pending_readings and travel <= RELEASE_M,
                         0., tick, **common, **well_evidence)
            self._credit(f"open_{name}_lid", opened and self.last_closed_sample == sample,
                         DWELL_S, tick, **common, **well_evidence)
            if name == "unknown":
                self._credit("insert_unknown", opened and seated, DWELL_S, tick, **common, **well_evidence)
            self._credit(f"return_{name}", racked and sample in self.samples_in_well and (opened or sample == "S2"),
                         DWELL_S, tick, **common, **rack_evidence)

    def result(self):
        checks = {}
        for key in CRITERIA:
            passed = key in self.completed
            if key.startswith("return"):
                passed = passed and self.ticks[key] >= math.ceil(DWELL_S * HZ)
            evidence = self.completed[key] if passed else self.observed.get(key, {})
            checks[key] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
