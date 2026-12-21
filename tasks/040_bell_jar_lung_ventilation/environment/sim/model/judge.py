"""Advance task progress only on consecutive measured physical predicates."""
import math

import numpy as np

from .apparatus import BELL, LOOP
from .robot import ARM


class Contacts:
    def __init__(self, dt):
        import omni.physx

        self.dt = dt
        self.events = []
        self.names = {}
        self.report = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.read)

    def read(self, headers, points):
        from pxr import PhysicsSchemaTools

        for entry in headers:
            if not entry.num_contact_data:
                continue
            pair = []
            for actor in (entry.actor0, entry.actor1, entry.collider0, entry.collider1):
                if actor not in self.names:
                    self.names[actor] = str(PhysicsSchemaTools.intToSdfPath(actor))
                pair.append(self.names[actor])
            if not any(name.startswith("/World/") for name in pair):
                continue
            rows = points[entry.contact_data_offset:entry.contact_data_offset + entry.num_contact_data]
            force = sum(abs(float(np.dot(row.impulse, row.normal))) / self.dt for row in rows)
            if force >= .025:
                self.events.append((pair, force))

    def force(self, first, second):
        return sum(force for pair, force in self.events
                   if any(first in name for name in pair) and any(second in name for name in pair))

    def close(self):
        self.report = None


CRITERIA = ("engage_loop", "draw_diaphragm", "observe_inflation",
            "return_diaphragm", "observe_deflation", "withdraw")
PERCENTS = (10, 30, 40, 60, 90, 100)


class Judge:
    def __init__(self, config, origin, dt, pull_tolerance_m):
        self.dt = dt
        self.origin = np.array(origin)
        self.spec = config["apparatus"]
        self.pull_tolerance_m = pull_tolerance_m
        self.jack_loads = np.zeros(2)
        self.load_response = -math.expm1(-dt / .025)
        self.timers = {key: 0. for key in CRITERIA}
        self.completed = {}
        self.latest_checks = {key: {} for key in CRITERIA}
        self.progress = []
        self.support_pose = None
        self.seated_support_observed = False
        self.support_observed = False
        self.saw_work_stroke = False
        self.saw_inflation = False
        self.saw_return = False
        self.peak = 0.0
        self.lowest = float("inf")
        self.max_tilt = 0.0
        self.max_drift = 0.0
        self.max_contact = {"right_loop": 0.0, "jack_support": 0.0}
        self.first_unexpected = None
        self.latest = {}
        self.max_tracking = 0.0

    @property
    def complete(self):
        return all(key in self.completed for key in CRITERIA)

    def record(self, key, valid, duration, time, measurements, *, dynamic=False):
        self.timers[key] = self.timers[key] + self.dt if valid else 0.
        evidence = dict(measurements, sim_time_s=time)
        self.latest_checks[key] = evidence
        if self.timers[key] + 1e-8 >= duration:
            row = dict(evidence, status="passed", percent=PERCENTS[CRITERIA.index(key)],
                       condition_duration_s=self.timers[key])
            self.completed[key] = row
            return True
        if dynamic:
            self.completed.pop(key, None)
        return False

    def sample(self, time, bell, travel, inflation, contacts, tip, tracking):
        height = float(bell[2, 3] - self.origin[2])
        tilt = math.acos(float(np.clip(bell[2, 2], -1., 1.)))
        drift = float(np.linalg.norm(bell[:2, 3] - self.origin[:2]))
        loop = contacts.force(ARM + "/Hand/", LOOP)
        minimum = self.spec["min_contact_n"]
        forces = np.array([contacts.force(BELL, f"/BellJarStand/{side}Jack/TopPlate")
                           for side in ("Left", "Right")])
        self.jack_loads += (forces - self.jack_loads) * self.load_response
        both_jacks = bool(np.all(self.jack_loads > minimum))
        raw_both_jacks = bool(np.all(forces > minimum))
        support = float(forces.sum())
        stable = abs(height) < .006 and tilt < .08 and drift < .006
        pulled = abs(travel - self.spec["stroke_m"]) <= self.pull_tolerance_m
        near_rest = abs(travel) <= self.spec["end_tolerance_m"]
        at_rest = abs(travel) <= .001
        expected_expansion = float(np.clip(travel / self.spec["stroke_m"], 0., 1.))
        right_clear = np.linalg.norm(tip - bell[:3, 3]) > .092 and loop < minimum
        if stable and raw_both_jacks:
            self.support_pose = bell.copy()
        elif not stable or (self.support_pose is not None
                            and np.max(np.abs(bell - self.support_pose)) > .0005):
            self.support_pose = None
        self.support_observed = self.support_pose is not None
        if not (self.support_observed and at_rest):
            self.seated_support_observed = False
        elif self.saw_return and raw_both_jacks and loop < minimum:
            self.seated_support_observed = True
        self.latest = dict(
            sim_time_s=time, bell_height_m=height, tilt_rad=tilt, diaphragm_down_m=travel,
            lung_expansion=inflation, right_loop_n=loop,
            horizontal_bell_drift_m=drift, both_jacks_bearing=both_jacks,
            jack_support_n=support, seated_support_observed=self.seated_support_observed,
            max_joint_error_rad=tracking, right_index_xyz_m=tip.tolist(),
        )
        self.max_tracking = max(self.max_tracking, tracking)
        self.peak = max(self.peak, travel)
        self.lowest = min(self.lowest, travel)
        self.max_tilt = max(self.max_tilt, tilt)
        self.max_drift = max(self.max_drift, drift)
        for name, force in (("right_loop", loop), ("jack_support", support)):
            self.max_contact[name] = max(force, self.max_contact[name])
        for pair, force in contacts.events:
            if force < .45 or not any(path.startswith(ARM) for path in pair[:2]):
                continue
            feet = any("/panda_link0" in path for path in pair[:2])
            workspace = any("/SharedTaskTable" in path or "/BellJarStand" in path for path in pair)
            shell = any(path.startswith(BELL) for path in pair[:2])
            wrong_loop = LOOP in pair[:2] and not any(path.startswith(ARM + "/Hand/") for path in pair[:2])
            if ((workspace and not feet) or shell or wrong_loop) and self.first_unexpected is None:
                self.first_unexpected = {"sim_time_s": time, "pair": pair, "force_n": force}

        supported = stable and both_jacks
        engaged = supported and loop > minimum and near_rest
        drawing = supported and loop > minimum and pulled
        if drawing:
            self.saw_work_stroke = True
        inflating = (drawing and inflation >= .97 * expected_expansion)
        returned = self.saw_work_stroke and stable and self.support_observed and at_rest
        if returned:
            self.saw_return = True
        deflating = (
            self.saw_inflation and self.saw_return and stable and self.support_observed
            and at_rest and inflation < .1
        )
        withdrawn = (
            self.saw_return and stable and at_rest and self.seated_support_observed and right_clear
        )

        self.record("engage_loop", engaged, .038, time, self.latest)
        self.record("draw_diaphragm", drawing, .025, time, self.latest)
        inflation_passed = self.record(
            "observe_inflation", inflating, self.spec["observation_s"], time, self.latest,
        )
        if inflation_passed:
            self.saw_inflation = True
        self.record("return_diaphragm", returned, .030, time, self.latest)
        self.record(
            "observe_deflation", deflating, self.spec["observation_s"], time, self.latest,
        )
        self.record("withdraw", withdrawn, .25, time, self.latest, dynamic=True)

    def result(self):
        checks = {}
        for key in CRITERIA:
            passed = key in self.completed
            evidence = self.completed.get(key, dict(status="failed", **self.latest_checks[key]))
            checks[key] = {"passed": passed, "evidence": evidence}
        progress = [dict(self.completed[key], criterion=key) for key in CRITERIA if key in self.completed]
        return {
            "scoring_policy": "independent_progress",
            "success": self.complete,
            "last_progress_percent": max((row["percent"] for row in progress), default=0),
            "sim_duration_to_success_s": self.completed["withdraw"]["sim_time_s"] if self.complete else None,
            "scoring_checks": checks,
            "progress": progress,
            "latest": self.latest,
            "peak_diaphragm_travel_m": self.peak,
            "lowest_diaphragm_travel_m": self.lowest,
            "max_bell_tilt_rad": self.max_tilt,
            "max_horizontal_bell_drift_m": self.max_drift,
            "peak_contacts_n": self.max_contact,
            "first_unexpected_contact": self.first_unexpected,
            "max_joint_tracking_error_rad": self.max_tracking,
        }
