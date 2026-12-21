"""Independent checks from simulated fluid, vessel pose, and measured colors."""
from collections import Counter
import math
import numpy as np

from simbench.workcell.native_session import OrderedChecks
from simbench.config.task_config import load_task_config


RULES = ({'target_ml': 5.0,
  'cross_sample_max_ml': 1e-05,
  'cup_return_position_m': 0.007,
  'cup_return_upright_min_dot': 0.995},
 {'target_ml': 5.0,
  'cross_sample_max_ml': 1e-05,
  'cup_return_position_m': 0.007,
  'cup_return_upright_min_dot': 0.995},
 {'minimum_loaded_ml': 0.24},
 {'exact_drops': 3, 'minimum_tip_clearance_m': 0.004},
 {'exact_drops': 3, 'minimum_tip_clearance_m': 0.004},
 {'minimum_stable_s': 2.0,
  'dropper_return_position_m': 0.007,
  'dropper_return_upright_min_dot': 0.995,
  'product_rgb': [0.53, 0.014, 0.024],
  'product_rgb_absolute_tolerance': 0.015,
  'baseline_rgb': [0.75, 0.85, 0.7],
  'baseline_rgb_absolute_tolerance': 0.035,
  'minimum_colour_separation': 0.35})


class Checks:
    def __init__(self, path, hz, model, initial):
        task = load_task_config(path.resolve().parents[2])
        self.steps = tuple(row.id for row in task.criteria)
        self.trackers = tuple(OrderedChecks((name,), hz) for name in self.steps)
        self.rules = RULES
        self.sample_errors_ml = tuple(task.relative_tolerance_for(row["target_ml"]) for row in RULES[:2])
        self.model, self.initial = model, initial
        self.drops = {"FeCl3":0,"FeCl2":0}
        self.release_heights = {}
        self.drop_clearance = dict.fromkeys(self.drops, math.inf)
        self.early_dose = dict.fromkeys(self.drops, False)
        self.events_read = 0

    def seated(self, poses, name, position, up):
        p, r = poses[name]
        distance = float(np.linalg.norm(p-self.initial[name][0]))
        upright = float(r.apply([0,0,1])[2])
        return distance <= position and upright >= up, distance, upright

    def observe(self, tick, poses, *, dropper_contact):
        m = self.model
        for event in m.events[self.events_read:]:
            if event.get("kind") != "KSCN":
                continue
            if event["event"] == "release" and not event["inside_stock_at_release"]:
                tip = np.asarray(event["position_m"])
                heights = {}
                for name in self.drops:
                    origin, rotation = poses[name + "_Tube"]
                    local_z = rotation.inv().apply(tip - origin)[2]
                    heights[name] = float(local_z - m.meta["tube_profiles"][name]["rim_z_m"])
                self.release_heights[event["id"]] = heights
            elif event["event"] == "liquid_contact":
                name = event["tube"]
                self.drops[name] += 1
                heights = self.release_heights.pop(event["id"], {})
                self.drop_clearance[name] = min(self.drop_clearance[name], heights.get(name, -math.inf))
                sample_index = 0 if name == "FeCl3" else 1
                sample = self.trackers[sample_index]
                observed = sample.completed.get(self.steps[sample_index], sample.evidence)
                self.early_dose[name] |= not (
                    "transferred_ml" in observed
                    and abs(observed["transferred_ml"] - self.rules[sample_index]["target_ml"])
                    <= self.sample_errors_ml[sample_index] + 1e-12
                    and observed["cross_sample_ml"] < self.rules[sample_index]["cross_sample_max_ml"]
                )
        self.events_read = len(m.events)
        for index, tracker in enumerate(self.trackers):
            if tracker.current is not None:
                self._observe_check(index, tracker, tick, poses, dropper_contact)

    def _observe_check(self, index, tracker, tick, poses, dropper_contact):
        m = self.model
        rule = self.rules[index]
        if index in (0,1):
            name, other = ("FeCl3","FeCl2") if index == 0 else ("FeCl2","FeCl3")
            if self.drops[name]:
                return
            seated, distance, upright = self.seated(poses,name+"_Cup",rule["cup_return_position_m"],
                                                    rule["cup_return_upright_min_dot"])
            sample, cross = m.tubes[name][name], m.tubes[name][other]
            target, tolerance = rule["target_ml"], self.sample_errors_ml[index]
            tracker.update(seated and abs(sample - target) <= tolerance + 1e-12
                        and cross < rule["cross_sample_max_ml"],0,tick,
                        transferred_ml=sample,cross_sample_ml=cross,cup_distance_m=distance,cup_upright_dot=upright)
        elif index == 2:
            tracker.update(m.pipette >= rule["minimum_loaded_ml"] and not any(self.drops.values()),0,tick,
                        pipette_loaded_ml=m.pipette, premature_doses=dict(self.drops))
        elif index in (3,4):
            name = "FeCl3" if index == 3 else "FeCl2"
            clearance = self.drop_clearance[name]
            tracker.update(not self.early_dose[name] and self.drops[name] == rule["exact_drops"] and math.isfinite(clearance)
                        and clearance >= rule["minimum_tip_clearance_m"],0,tick,
                        drops=self.drops[name],tip_clearance_m=clearance if math.isfinite(clearance) else None,
                        premature_dose=self.early_dose[name])
        else:
            seated, distance, upright = self.seated(poses,"Pipette",rule["dropper_return_position_m"],
                                                    rule["dropper_return_upright_min_dot"])
            ferric, ferrous = m.colours["FeCl3"],m.colours["FeCl2"]
            counts = all(self.drops[key] == self.rules[3+index]["exact_drops"]
                         for index,key in enumerate(("FeCl3","FeCl2")))
            position, rotation = poses["Pipette"]
            difference = float(np.linalg.norm(np.asarray(ferric) - np.asarray(ferrous)))
            tracker.update(seated and not dropper_contact and counts
                        and np.allclose(ferric,rule["product_rgb"],rtol=0,atol=rule["product_rgb_absolute_tolerance"])
                        and np.allclose(ferrous,rule["baseline_rgb"],rtol=0,atol=rule["baseline_rgb_absolute_tolerance"])
                        and difference >= rule["minimum_colour_separation"],
                        rule["minimum_stable_s"],tick,dropper_distance_m=distance,dropper_upright_dot=upright,
                        dropper_position_m=position.tolist(),dropper_home_m=self.initial["Pipette"][0].tolist(),
                        dropper_up=rotation.apply([0,0,1]).tolist(),dropper_gripper_contact=dropper_contact,
                        rgb_separation=difference,iron_iii_rgb=np.asarray(ferric).tolist(),iron_ii_rgb=np.asarray(ferrous).tolist())


    def result(self):
        result = {"scoring_checks": {
            name: tracker.result()["scoring_checks"][name]
            for name, tracker in zip(self.steps, self.trackers)
        }}
        result["success"] = all(check["passed"] for check in result["scoring_checks"].values())
        model = self.model
        dose_events = [event for event in model.events if event.get("kind") == "KSCN"]
        # Bound the report while keeping the first and last events for long trials.
        trace_half = 32
        trace_limit = 2 * trace_half
        shown = (dose_events if len(dose_events) <= trace_limit
                 else dose_events[:trace_half] + dose_events[-trace_half:])
        event_fields = (
            "event", "id", "tick", "tube", "volume_ml", "inside_stock_at_release",
            "position_m", "local_m", "mouth_radial_m", "opening_m", "inner_radius_m",
            "rim_m", "radius_m",
        )
        dose_check = result["scoring_checks"]["dose_iron_iii"]
        dose_check["evidence"] = {
            **dose_check["evidence"],
            "delivery_trace": {
                "landed_by_tube": dict(self.drops),
                "delivered_ml_by_tube": {name: model.tubes[name]["KSCN"] for name in self.drops},
                "final_rgb_by_tube": {name: np.asarray(model.colours[name]).tolist() for name in self.drops},
                "event_counts": dict(Counter(event["event"] for event in dose_events)),
                "events_omitted": len(dose_events) - len(shown),
                "events": [{key: event[key] for key in event_fields if key in event} for event in shown],
            },
        }
        return result
