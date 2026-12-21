"""Track independently scored flame-test observations."""

import math

GROUPS = {
    "pick_up": ("grasp",),
    "baseline": ("baseline",),
    "sodium": ("sodium_dip", "sodium_flame"),
    "clean": ("acid_dip", "reburn"),
    "potassium": ("potassium_dip", "potassium_flame"),
    "return": ("return",),
}
SAMPLE_NAMES = tuple(name for samples in GROUPS.values() for name in samples)
PRECEDING_SAMPLE = {
    "sodium_flame": "sodium_dip",
    "reburn": "acid_dip",
    "potassium_flame": "potassium_dip",
}


class Checks:
    def __init__(self, cfg):
        self.hz = cfg["physics_hz"]
        self.process = cfg["process"]
        self.done = {}
        self.counts = {name: 0 for name in SAMPLE_NAMES}
        self.last = {}
        self.left_rack_time_s = None

    def valid(self, name, state, sample):
        held = min(state["pad_force_n"]) >= 0.12 and 0.0063 <= state["jaw_gap_m"] <= 0.0102
        if name == "grasp":
            return held and state["wire_lift_m"] >= 0.026
        if name == "return":
            return (
                state["wire_seat_error_m"] < 0.003
                and state["wire_speed_m_s"] < 0.008
                and state["rack_supported"]
                and max(state["pad_force_n"]) < 0.025
                and state["jaw_gap_m"] > 0.020
                and state["clear_of_returned_tool"]
            )
        if name.endswith("_dip"):
            return (
                held
                and state["liquid"] == name.removesuffix("_dip")
                and state["handle_dry"]
                and state["shaft_rim_clearance_m"] is not None
                and state["shaft_rim_clearance_m"] > 0.0015
            )
        if not held or not state["in_outer_flame"] or sample["normalized_heat"] < 0.74:
            return False
        flame = self.process["flame"]
        if name in ("baseline", "reburn"):
            return (
                sample["observed_band"] == "baseline"
                and sample["water_film"] < flame["clean_film_max"]
                and sample["acid_film"] < flame["clean_film_max"]
                and sample["sodium_load"] < flame["clean_sodium_max"]
                and (name == "baseline" or sample["washed_sodium"] > 0.08)
            )
        if name == "sodium_flame":
            return sample["observed_band"] == "sodium_yellow" and sample["na_emission"] > 0.12
        rays = state["through_cobalt"]
        return (
            sample["observed_band"] == "potassium_violet"
            and sample["k_emission"] > 0.11
            and sample["sodium_load"] < flame["clean_sodium_max"]
            and rays is not None
            and rays["clear_rays"] >= 4
            and rays["minimum_edge_m"] > 0.004
            and rays["loop_ray_hits_plate"]
        )

    def observe(self, tick, state, sample):
        if len(self.done) == len(SAMPLE_NAMES):
            return

        time_s = tick / self.hz
        if (
            self.left_rack_time_s is None
            and state["wire_seat_error_m"] >= 0.003
            and not state["rack_supported"]
        ):
            self.left_rack_time_s = time_s

        for name in SAMPLE_NAMES:
            if name in self.done:
                continue

            reading = {
                key: state[key]
                for key in (
                    "pad_force_n",
                    "jaw_gap_m",
                    "wire_lift_m",
                    "liquid",
                    "dip_depth_m",
                    "through_cobalt",
                    "wire_seat_error_m",
                    "wire_speed_m_s",
                    "rack_supported",
                )
            }
            reading.update(sample, tick=tick, time_s=time_s)
            if name == "return" and self.left_rack_time_s is not None:
                reading["prior_off_rack_time_s"] = self.left_rack_time_s
            self.last[name] = reading

            preceding = PRECEDING_SAMPLE.get(name)
            ready_after_dip = preceding is None or preceding in self.done
            ready_after_departure = name != "return" or self.left_rack_time_s is not None
            valid = (
                ready_after_dip
                and ready_after_departure
                and self.valid(name, state, sample)
            )
            self.counts[name] = self.counts[name] + 1 if valid else 0
            required = math.ceil(self.hz * self.process["continuous_s"][name])
            if self.counts[name] >= required:
                self.done[name] = dict(reading, dwell_s=self.counts[name] / self.hz)
                self.counts[name] = 0

    def result(self):
        checks = {}
        for step, names in GROUPS.items():
            passed = all(name in self.done for name in names)
            evidence = {name: self.done[name] for name in names if name in self.done}
            if not passed:
                missing = next(name for name in names if name not in self.done)
                evidence["last_reading"] = self.last.get(missing, {})
            status = "passed" if passed else "failed"
            checks[step] = {"passed": passed, "evidence": dict(evidence, status=status)}
        success = all(check["passed"] for check in checks.values())
        return {"success": success, "scoring_checks": checks}
