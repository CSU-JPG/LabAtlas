"""Score the two doses, bath setup and equal-age comparison independently."""
import numpy as np

from model import asset_geometry as eq, operations as op
from model.measurements import Measurements
from model.scene import HZ

CRITERIA = ('dose_cold', 'dose_warm', 'return_scoops', 'set_timers', 'place_beakers', 'start_timers', 'compare')


class Checks(Measurements):
    def __init__(self, runtime):
        self.runtime = runtime
        self.meta = runtime.meta
        self.config = self.meta["configuration"]["task"]["acceptance"]
        self.contacts = op.Contacts(runtime)
        self.key_edges = {g:{"start":[],"seconds":[]} for g in eq.GROUPS}
        self.key_down = {g:{"start":False,"seconds":False} for g in eq.GROUPS}
        self.timer_duration = self.meta["experiment"]["timer_duration_s"]
        self.placements = {g:{} for g in eq.GROUPS}
        self.placement_stable_since = {}
        self.cup_drift = dict.fromkeys(eq.GROUPS,0.)
        self.openings = {}
        self.failures = []
        self.returned = dict.fromkeys(eq.GROUPS,False)
        self.zero = {}
        self.start_contacts = {}
        self.setting_contacts = {}

        self.completed = {}
        self.observed = {}
        self.scoops_moved = set()

    def _credit(self, name, valid, **evidence):
        sample = dict(sim_time_s=self.runtime.steps / HZ, stable_s=1. / HZ if valid else 0., **evidence)
        self.observed[name] = sample
        if valid:
            self.completed.setdefault(name, sample)

    def observe(self):
        now = self.runtime.steps / HZ
        objects = self.runtime.model.states
        groups = self.runtime.model.state()
        for index, name in enumerate(eq.GROUPS):
            row = groups[name]
            dose_ok, opening = self.dose(name, objects, row)
            self._observe_placement(name, index, now, objects[name + "_beaker"])
            self._credit("dose_" + name, dose_ok, opening=opening,
                         received_g=row["received_g"], pour_geometry=row["pour_geometry"])

        both_seated = all(p.get("currently_seated", False) for p in self.placements.values())
        settings = {g: row["timer_set_s"] for g, row in groups.items()}
        for name in eq.GROUPS:
            row = groups[name]
            failures = len(self.failures)
            setting_edges = self._observe_key(name, "seconds", now, objects)
            if setting_edges and name not in self.setting_contacts:
                self.setting_contacts[name] = len(self.failures) == failures
            failures = len(self.failures)
            starts = self._observe_key(name, "start", now, objects)
            if len(starts) == 1 and name not in self.start_contacts:
                self.start_contacts[name] = (len(self.failures) == failures and both_seated
                                             and settings[name] == self.timer_duration)
                self.placements[name]["timer_started_s"] = starts[0]
            countdown_done = (self.start_contacts.get(name) and starts and both_seated
                              and not row["timer_running"] and row["timer_display_s"] == 0
                              and row["timer_elapsed_s"] >= self.timer_duration)
            if countdown_done:
                self.zero.setdefault(name, now)
            else:
                self.zero.pop(name, None)

        self._credit("return_scoops", set(eq.GROUPS) == self.scoops_moved and all(self.returned.values()),
                     scoops_returned=self.returned.copy(), scoops_moved=sorted(self.scoops_moved))
        self._credit("set_timers", all(settings[g] == self.timer_duration and self.setting_contacts.get(g)
                     and not self.key_edges[g]["start"] for g in eq.GROUPS), timer_set_s=settings)
        limit = self.config["maximum_between_placements_s"]
        placements = {g: dict(p) for g, p in self.placements.items()}
        self._credit("place_beakers", both_seated and all(self.gap(k) <= limit for k in ("immersed_s", "seated_s")),
                     placements=placements)
        started = (self.gap("timer_started_s") <= self.config["maximum_between_starts_s"]
                   and all(self.start_contacts.get(g) and len(self.key_edges[g]["start"]) == 1
                           and not self.key_down[g]["start"] for g in eq.GROUPS))
        self._credit("start_timers", started,
                     start_presses_s={g: self.key_edges[g]["start"][:] for g in eq.GROUPS},
                     starts_at_required_setup=self.start_contacts.copy())

        target = self.meta["experiment"]
        readings = {g: groups[g]["observed"] for g in eq.GROUPS}
        comparable = both_seated and all(
            readings[g] is not None and readings[g]["delivered_g"] >= self.config["minimum_dose_g"]
            and abs(readings[g]["elapsed_from_first_water_contact_s"] - target["observation_s"]) <= 1. / HZ
            and abs(readings[g]["temperature_c"] - target["temperature_c"][g]) <= self.config["temperature_tolerance_c"]
            and g in self.zero and now - self.zero[g] >= 1.
            and self.cup_drift[g] <= self.config["cup_motion_m"] for g in eq.GROUPS)
        self._credit("compare", comparable, matched_observations=readings, zero_s=self.zero.copy(),
                     cup_drift_m=self.cup_drift.copy())

    def result(self):
        if self.contacts.errors:
            raise RuntimeError(f"Timer or rack contact was unreadable: {self.contacts.errors[0]}")
        checks = {}
        for step in CRITERIA:
            passed = step in self.completed
            observed = self.completed.get(step, self.observed.get(step, {}))
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **observed}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}

    def gap(self,field):
        values = [self.placements[g].get(field) for g in eq.GROUPS]
        return float("inf") if None in values else abs(values[1]-values[0])

    def dose(self,name,objects,readout):
        dose = objects[name+"_dose"]
        cup = objects[name+"_beaker"]
        home = self.meta["objects"][name+"_dose"]["home_position_m"]
        cup_meta = self.meta["objects"][name+"_beaker"]
        held = self.contacts.bilateral(name+"_dose","right")
        rotation = op.Rotation.from_quat(np.roll(dose["quaternion_wxyz"],-1))
        lip = np.asarray(dose["position_m"])+rotation.apply(eq.SCOOP_LIP)
        position = np.asarray(cup["position_m"])
        if held and np.linalg.norm(np.asarray(dose["position_m"]) - home) > .015:
            self.scoops_moved.add(name)
        xy = float(np.linalg.norm(lip[:2]-position[:2]))
        height = float(lip[2]-position[2]-cup_meta["rim_m"])
        if (held and dose["position_m"][2]>home[2]+.015 and xy<=self.config["opening_alignment_m"]
                and .010<height<.10):
            self.openings.setdefault(name,{"offset_m":xy,"clearance_m":height})
        self.returned[name] = bool(np.linalg.norm(np.asarray(dose["position_m"])-home)<self.config["return_position_m"]
                               and np.degrees(rotation.magnitude())<self.config["return_angle_deg"]
                               and np.linalg.norm(dose["linear_velocity_mps"])<.018 and not held)
        pour = readout["pour_geometry"]
        valid = bool(name in self.openings and readout["received_g"]>=self.config["minimum_dose_g"]
                     and pour is not None and .009<pour["clearance_m"]<.048)
        return valid,self.openings.get(name)

