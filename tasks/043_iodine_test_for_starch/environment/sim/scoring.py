"""Read physical presses, matching liquids, reciprocal mixing and final poses."""

from collections import deque
import math

import numpy as np
from pxr import PhysicsSchemaTools

from model.measurements import Measurements, _rotation

STEPS = (
    "dispense_starch","return_starch_sampler","dispense_water","return_water_sampler",
    "iodine_starch","iodine_water","return_iodine","mix_starch","mix_water","settle_cups",
)
SAMPLES = {
    "dispense_starch":"starch","return_starch_sampler":"starch",
    "dispense_water":"water","return_water_sampler":"water",
}
IODINE = {"iodine_starch":"starch_cup","iodine_water":"water_cup"}
MIXING = {"mix_starch":"starch_cup","mix_water":"water_cup"}
TOOLS = ("starch_sampler","water_sampler","iodine")
CUPS = ("starch_cup","water_cup")


class Checks(Measurements):
    def __init__(self, runtime):
        import omni.physx

        self.hz = runtime.meta["physics_hz"]
        self.completed, self.observed, self.stable_ticks = {}, {}, {}
        self.r = runtime
        self.a, self.x = runtime.meta["acceptance"],runtime.meta["experiment"]
        initial = runtime.read_state()
        self.contacts, self.moved = {}, set()
        self.strokes = {name:dict(rest=self._relative_q(name,initial), fraction=0.,
                                  contacted=False, pending=None, records=[]) for name in TOOLS}
        self.motion = {cup: deque() for cup in CUPS}
        self.last_motion = dict.fromkeys(CUPS)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)

    def _on_contact(self, headers, data):
        now = self.r.steps / self.hz
        for head in headers:
            if not head.num_contact_data:
                continue
            start = head.contact_data_offset
            impulse = sum(math.hypot(*data[i].impulse) for i in range(start,start+head.num_contact_data))
            if impulse > 1e-11:
                pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(getattr(head,key)))
                                    for key in ("actor0","actor1")))
                self.contacts[pair] = now

    def _released(self, name, state, now, quiet=False):
        root = self.r.meta["robot"]["root"]
        obj = self.r.meta["objects"][name]
        paths = [obj["root"]]
        if "actuator_root" in obj:
            paths.append(obj["actuator_root"])
        return (name in self.moved and self._home(name,state,quiet=quiet)
                and not any(self._touching(path,root,now,recent=.06) for path in paths))

    def _track_strokes(self, state, held, now):
        for name, stroke in self.strokes.items():
            travel = self.r.meta["objects"][name]["stroke_m"]
            fraction = (stroke["rest"] - self._relative_q(name,state)) / travel
            if fraction - stroke["fraction"] > 1e-5 and self._press_contact(name,now):
                stroke["contacted"] = True
            stroke["fraction"] = fraction
            if fraction >= self.a["full_stroke_fraction"] and stroke["pending"] is None:
                if name == "iodine":
                    target, geometry = self._iodine_target(state)
                else:
                    sample = name.removesuffix("_sampler")
                    target = sample + "_cup"
                    geometry = self._nozzle(name,state)
                valid = bool(held[name] and stroke["contacted"] and target is not None
                             and geometry[target]["inside_opening"])
                record = dict(full_at_s=now, reset_at_s=None, target=target, valid=valid,
                              measured_fraction=float(fraction), nozzle=geometry.get(target))
                stroke["pending"] = record
                stroke["records"].append(record)
            elif fraction <= self.a["reset_stroke_fraction"]:
                if stroke["pending"] is not None:
                    stroke["pending"]["reset_at_s"] = now
                    stroke["pending"] = None
                stroke["contacted"] = False

    def _sample_matches(self, name, cup):
        other = "water" if name == "starch" else "starch"
        quantities = cup["sample_by_source_ml"]
        return (abs(quantities[name]-self.x["sample_volume_ml"])<=self.a["sample_volume_tolerance_ml"]
                and quantities[other]<=1e-5)

    def _iodine_check(self, name, cup):
        records = [r for r in self.strokes["iodine"]["records"] if r["target"]==name]
        dose = self.x["drop_volume_ml"] * self.x["presses_per_cup"]
        valid = (len(records)==self.x["presses_per_cup"]
                 and all(r["valid"] and r["reset_at_s"] is not None for r in records)
                 and abs(cup["iodine_ml"]-dose)<=.002)
        return valid, records

    def _mixing_check(self, cup, state, held, now):
        obj = state["objects"][cup]
        up = _rotation(obj["quaternion_wxyz"]).apply([0,0,1])
        tilt = math.degrees(math.acos(float(np.clip(up[2],-1,1))))
        displacement = obj["position_m"][2] - self.r.meta["objects"][cup]["home_position_m"][2]
        speed = float(np.linalg.norm(obj["linear_velocity_mps"]))
        omega = float(np.linalg.norm(obj["angular_velocity_radps"]))
        motion_speed = speed+.025*omega
        ready = (held[cup] and displacement>=self.a["shake_min_lift_m"]
                 and tilt<=self.x["shake_max_tilt_deg"]+.25 and speed<=.20 and omega<=2.)
        snapshot = dict(cup=cup,time_s=now,position_m=obj["position_m"],quaternion_wxyz=obj["quaternion_wxyz"],
                        lift_m=float(displacement),tilt_deg=tilt,linear_speed_mps=speed,
                        angular_speed_radps=omega,motion_speed_mps=motion_speed)
        motion = self.motion[cup]
        if ready and motion_speed>=self.a["shake_min_speed_mps"]:
            self.last_motion[cup] = now
        if not ready or self.last_motion[cup] is None or now-self.last_motion[cup]>.35:
            motion.clear()
            self.last_motion[cup] = None
            return False, snapshot
        motion.append(snapshot)
        duration, tolerance = self.x["shake_duration_s"], .5
        while len(motion)>1 and now-motion[0]["time_s"]>duration+tolerance:
            motion.popleft()
        elapsed = now-motion[0]["time_s"]
        if elapsed<duration-tolerance:
            return False, dict(snapshot,measured_window_s=elapsed)
        evidence = self._shake_measurement(motion)
        valid = (evidence["active_fraction"]>=.65 and evidence["equivalent_path_length_m"]>=.020
                 and evidence["measured_reciprocating_motion"])
        if valid:
            motion.clear()
            self.last_motion[cup] = None
        return valid, dict(cup=cup,**evidence)


    def _credit(self, step, valid, hold, now, **evidence):
        if step in self.completed:
            return
        ticks = self.stable_ticks.get(step, 0) + 1 if valid else 0
        self.stable_ticks[step] = ticks
        observed = dict(sim_time_s=now, stable_s=ticks / self.hz, **evidence)
        self.observed[step] = observed
        if ticks >= max(1, math.ceil(hold * self.hz)):
            self.completed[step] = observed

    def observe(self, tick):
        if len(self.completed) == len(STEPS):
            return
        state = self.r.read_state()
        now = tick / self.hz
        held = {name: any(self.bilateral(name, side, now) for side in ("left", "right"))
                for name in self.r.meta["objects"]}
        self.moved.update(name for name, grasped in held.items()
                          if grasped and name not in self.moved and not self._home_pose(name, state))
        self._track_strokes(state, held, now)
        cups = state["cups"]
        for key, reagent in SAMPLES.items():
            if key in self.completed:
                continue
            sampler = reagent + "_sampler"
            cup = cups[reagent + "_cup"]
            if key.startswith("return_"):
                valid = self._released(sampler, state, now)
                self._credit(key, valid, 0, now, sampler=sampler, pose=state["objects"][sampler],
                             moved=sampler in self.moved, released=valid)
            else:
                records = self.strokes[sampler]["records"]
                remaining = state["tools"][sampler]["remaining_ml"]
                valid = (len(records) == 1 and records[0]["valid"] and self._sample_matches(reagent, cup)
                         and remaining <= self.a["sample_volume_tolerance_ml"])
                self._credit(key, valid, 0, now, delivered_ml=cup["sample_by_source_ml"],
                             remaining_ml=remaining, stroke=dict(records[0]) if records else None)

        iodine = {name: self._iodine_check(name, cups[name]) for name in CUPS}
        for key, name in IODINE.items():
            valid, records = iodine[name]
            self._credit(key, valid, 0, now, cup=name, iodine_ml=cups[name]["iodine_ml"],
                         presses=[dict(record) for record in records])
        if "return_iodine" not in self.completed:
            released = self._released("iodine", state, now)
            self._credit("return_iodine", released, 0, now, pose=state["objects"]["iodine"],
                         moved="iodine" in self.moved, released=released)

        for key, name in MIXING.items():
            if key in self.completed:
                continue
            cup = cups[name]
            has_sample = cup["sample_by_source_ml"][name.removesuffix("_cup")] > 1e-5
            has_iodine = cup["iodine_ml"] > 1e-5
            if has_sample and has_iodine:
                valid, evidence = self._mixing_check(name, state, held, now)
            else:
                self.motion[name].clear()
                self.last_motion[name] = None
                valid, evidence = False, {}
            self._credit(key, valid, 0, now, **evidence, sample_ml=cup["sample_ml"],
                         iodine_ml=cup["iodine_ml"])

        if "settle_cups" not in self.completed:
            ready = {name: (self._sample_matches(name.removesuffix("_cup"), cups[name])
                            and iodine[name][0] and self._released(name, state, now, quiet=True))
                     for name in CUPS}
            self._credit("settle_cups", all(ready.values()), self.x["scored_settle_s"], now,
                         cups={name: {k: cups[name][k] for k in ("sample_ml", "iodine_ml", "colour_observation")}
                               for name in CUPS}, cups_ready=ready, spilled_ml=state["material"]["spilled_ml"])

    def result(self):
        checks = {}
        for step in STEPS:
            passed = step in self.completed
            observed = self.completed.get(step, self.observed.get(step, {}))
            checks[step] = {"passed": passed,
                            "evidence": {"status": "passed" if passed else "failed", **observed}}
        return {"scoring_policy": "independent_progress", "success": len(self.completed) == len(STEPS),
                "scoring_checks": checks}
