"""Check independent saline preparation operations and their actual liquid contents."""
import json
import math

import numpy as np

from model.process import Z
from model.seating import seating, seated_geometry, source_seating, source_seated_geometry


class Checks:
    def __init__(self, benchmark, cell):
        self.criteria = tuple(row["id"] for row in json.loads(benchmark.read_text())["scoring"]["criteria"])
        self.cell = cell
        self.cap_window = None
        self.ticks = dict.fromkeys(self.criteria, 0)
        self.completed = {}
        self.observed = {}

    def _record(self, step, valid, seconds=0., *, frames=1, **reading):
        if step in self.completed:
            return
        c = self.cell
        self.ticks[step] = self.ticks[step] + frames if valid else 0
        evidence = dict(sim_time_s=c.tick / c.hz, stable_s=self.ticks[step] / c.hz, **reading)
        self.observed[step] = evidence
        if self.ticks[step] >= max(1, math.ceil(seconds * c.hz)):
            self.completed[step] = evidence

    def _transfer(self, source, target, field="g"):
        return self.cell.process.accumulated_transfers.get((source, target), {}).get(field, 0.)

    def _mixture(self, vessel, concentration, mass):
        c = self.cell
        actual = c.process.contents[vessel]
        percent = 100*actual.concentration
        in_range = (abs(actual.total-mass) <= c.spec["batch_tolerance_g"] and
                    abs(percent-concentration) <= c.spec["concentration_tolerance_percent"])
        return in_range, actual.total, percent

    def observe(self):
        c = self.cell
        p, s = c.process, c.spec
        if len(self.completed) == len(self.criteria):
            return
        opened = p.salt_stock_state(c.poses)["mouth_open"]
        tared = c.scale.tare_event is not None
        self._record("tare_and_open", tared and opened, tare=c.scale.tare_event, mouth_open=opened)

        spoon_salt = self._transfer("spoon", "boat", "NaCl_g")
        self._record("weigh_salt", tared and bool(p.stock.events)
                     and spoon_salt >= s["salt_target_g"] - s["scale_tolerance_g"]
                     and c.scale.settled() and abs(c.scale.net - s["salt_target_g"]) <= s["scale_tolerance_g"],
                     s["scale_stability_s"], scale_g=c.scale.net, spoon_transferred_g=spoon_salt)
        salt = self._transfer("boat", "stock", "NaCl_g")
        if "transfer_salt" not in self.completed:
            stopper = source_seating(c) if abs(salt - s["salt_target_g"]) <= s["scale_tolerance_g"] else None
            self._record("transfer_salt", stopper is not None and source_seated_geometry(stopper)
                         and stopper["support_n"] > .35, transferred_g=salt, salt_stopper=stopper)

        water_reading = p.meniscus("cylinder_water", c.poses, c.velocities)
        water_ml = water_reading["observed_ml"] if water_reading is not None else None
        pure_water = bool(p.contents["cylinder_water"].concentration <= 1e-6)
        for step, target in (("measure_stock_water", s["first_water_ml"]),
                             ("measure_dilution_water", s["second_water_ml"])):
            self._record(step, pure_water and water_ml is not None and abs(water_ml - target) <= s["cylinder_tolerance_ml"],
                         s["meniscus_observation_s"], volume_ml=water_ml, water_uncontaminated=pure_water)

        stock_ok, stock_g, stock_percent = self._mixture("stock", 6., 50.)
        water = self._transfer("cylinder_water", "stock", "water_g")
        undissolved = p.contents["stock"].solid
        self._record("dissolve_stock", stock_ok and "stock" in p.finished_mix and undissolved < .002
                     and abs(water - s["first_water_ml"]) <= s["cylinder_tolerance_ml"],
                     stock_g=stock_g, stock_percent=stock_percent, water_g=water,
                     undissolved_g=undissolved, stir_travel_m=p.exposure["stock"])

        aliquot = p.meniscus("cylinder_stock", c.poses, c.velocities)
        aliquot_ml = aliquot["observed_ml"] if aliquot is not None else None
        stock_target = s["dilution_stock_g"] / s["stock_density_g_ml"]
        stock_concentration = 100. * p.contents["cylinder_stock"].concentration
        stock_source = self._transfer("stock", "cylinder_stock") > 0.
        self._record("measure_stock_aliquot", stock_source and aliquot_ml is not None
                     and abs(aliquot_ml - stock_target) <= s["cylinder_tolerance_ml"]
                     and abs(stock_concentration - 6.) <= s["concentration_tolerance_percent"],
                     s["meniscus_observation_s"], volume_ml=aliquot_ml, concentration_percent=stock_concentration)
        delivered = self._transfer("cylinder_stock", "diluted")
        salt_delivered = self._transfer("cylinder_stock", "diluted", "NaCl_g")
        delivery_percent = 100. * salt_delivered / delivered if delivered > 0. else 0.
        self._record("transfer_stock_aliquot", abs(delivered - s["dilution_stock_g"])
                     <= s["cylinder_tolerance_ml"] * s["stock_density_g_ml"]
                     and abs(delivery_percent - 6.) <= s["concentration_tolerance_percent"],
                     transferred_g=delivered, concentration_percent=delivery_percent)
        dilution_ok, diluted_g, diluted_percent = self._mixture("diluted", 3., 50.)
        water = self._transfer("cylinder_water", "diluted", "water_g")
        self._record("dilute_stock", dilution_ok and "diluted" in p.finished_mix
                     and abs(water - s["second_water_ml"]) <= s["cylinder_tolerance_ml"],
                     dilution_g=diluted_g, dilution_percent=diluted_percent, water_g=water,
                     stir_travel_m=p.exposure["diluted"])
        self._products()

    def _products(self):
        step = "bottle_products"
        if step in self.completed:
            return
        c = self.cell
        stock, stock_g, stock_percent = self._mixture("bottle6", 6., 25.)
        dilute, dilute_g, dilute_percent = self._mixture("bottle3", 3., 50.)
        evidence = dict(stock_bottle_g=stock_g, stock_percent=stock_percent,
                        dilution_bottle_g=dilute_g, dilution_percent=dilute_percent)
        duration = c.spec["final_observation_s"]
        if not (stock and dilute):
            self.cap_window = None
            self._record(step, False, duration, **evidence)
            return
        caps = seating(c)
        names = ("bottle6", "stopper6", "bottle3", "stopper3")
        hands_off = not any(force > .025 for name in names for side in c.arms
                            for force in c.finger_force(name, side))
        valid = hands_off and seated_geometry(caps) and all(
            c.poses[bottle][1].apply(Z)[2] > .998 for bottle in ("bottle6", "bottle3"))
        evidence.update(stoppers=caps, hands_off=hands_off)
        if not valid:
            self.cap_window = None
            self._record(step, False, duration, **evidence)
            return
        position = np.asarray([c.poses[name][0] for name in names])
        supports = np.asarray([caps[name]["support_n"] for name in ("bottle6", "bottle3")])
        if self.cap_window is None:
            self.cap_window = c.tick, position, supports
            return
        start, start_position, support_sum = self.cap_window
        elapsed = c.tick - start
        support_sum += supports
        if elapsed < c.hz // 24:
            return
        average = support_sum / (elapsed + 1)
        speeds = np.linalg.norm(position - start_position, axis=1) / (elapsed / c.hz)
        stable = bool(np.min(average) > .07 and np.all(speeds < [.005, .007, .005, .007]))
        self.cap_window = c.tick, position, supports
        self._record(step, stable, duration, frames=elapsed, **evidence, mean_support_n=average.tolist(),
                     motion_m_s=dict(zip(names, speeds.tolist(), strict=True)))

    def result(self):
        checks = {}
        for step in self.criteria:
            passed = step in self.completed
            evidence = self.completed.get(step, self.observed.get(step, {}))
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
