"""Score each Boyle-law reading and the physical return separately."""
from collections import deque

import numpy as np


STEPS = ("baseline", "compress_35", "compress_25", "unload")


class Checks:
    def __init__(self, cell):
        self.cell = cell
        self.apparatus = cell.cfg["apparatus"]
        self.sampling = cell.cfg["sampling"]
        self.targets = dict(zip(STEPS[:3], self.apparatus["sample_barrel_volumes_ml"], strict=True))
        window = round(cell.hz * self.sampling["provisional_window_s"])
        self.histories = {step: deque(maxlen=window) for step in self.targets}
        self.compressed = False
        self.released_at = None
        self.completed = {}
        self.latest = {}

    def observe(self):
        c = self.cell
        a, s = self.apparatus, self.sampling
        volume = c.volume()
        pressure = c.air.absolute_kpa
        temperature = c.air.sensor_c
        force = np.linalg.norm(c.contacts.get_normal_contact_force_matrix(c.dt).numpy(), axis=-1)
        shift = float(np.linalg.norm(c.position(c.base) - c.point))
        c.gauge.show()
        dial = c.gauge.observe()["read_absolute_kpa"]
        cap_force = float(force[2:, 1].sum())
        evidence = {
            "sim_time_s": c.tick / c.hz, "barrel_volume_ml": volume, "barrel_read_ml": round(volume, 1),
            "temperature_c": temperature, "model_pressure_kpa": pressure, "absolute_dial_kpa": dial,
            "force_n": force.tolist(), "base_shift_m": shift,
        }
        ambient = shift < .005 and abs(temperature - a["ambient_temperature_c"]) <= s["temperature_from_initial_c"]
        quality = ambient and min(force[:2, 0]) >= 1. and abs(pressure - dial) < 3.
        for step, goal in self.targets.items():
            history = self.histories[step]
            ready = (quality and abs(volume - goal) <= s["provisional_volume_error_ml"]
                     and (step == "baseline" or cap_force >= 1.))
            if ready:
                history.append(pressure)
            else:
                history.clear()
            span = max(history) - min(history) if history else None
            sample = {**evidence, "target_ml": goal, "pressure_window_span_kpa": span,
                      "stable_s": len(history) / c.hz,
                      "total_volume_ml": volume + a["provisional_dead_volume_ml"]}
            self.latest[step] = sample
            if len(history) == history.maxlen and span <= s["provisional_max_pressure_span_kpa"] + .02:
                self.completed.setdefault(step, sample)

        initial = a["initial_barrel_volume_ml"]
        self.compressed |= cap_force >= 1. and volume < initial - .6
        if force.max() >= 1.:
            self.released_at = None
        elif self.released_at is None:
            self.released_at = c.tick
        released_s = (c.tick - self.released_at) / c.hz if self.released_at is not None else 0.
        sample = {**evidence, "arms_released_s": released_s, "previous_compression": self.compressed}
        self.latest["unload"] = sample
        if (self.compressed and ambient and released_s >= 1. and abs(volume - initial) < .6
                and abs(pressure - a["ambient_absolute_pressure_kpa"]) < 1.):
            self.completed.setdefault("unload", sample)

    def _relationship(self):
        samples = tuple(step for step in self.targets if step in self.completed)
        measured = [self.completed[step] for step in samples]
        volume = np.asarray([p["barrel_read_ml"] for p in measured]) + self.apparatus["provisional_dead_volume_ml"]
        pressure = np.asarray([p["absolute_dial_kpa"] for p in measured])
        r2 = None
        if len(samples) == len(self.targets) and np.ptp(pressure) > 0:
            inverse = 1. / volume
            fit = np.polyval(np.polyfit(inverse, pressure, 1), inverse)
            r2 = float(1. - np.sum((pressure - fit)**2) / np.sum((pressure - pressure.mean())**2))
        return {"measured_sample_steps": samples, "pressure_volume_products_kpa_ml": (pressure * volume).tolist(),
                "inverse_volume_r_squared": r2}

    def result(self):
        checks = {}
        for step in STEPS:
            passed = step in self.completed
            evidence = dict(self.completed.get(step, self.latest.get(step, {})))
            if step == "unload":
                evidence.update(self._relationship())
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(step["passed"] for step in checks.values()), "scoring_checks": checks}
