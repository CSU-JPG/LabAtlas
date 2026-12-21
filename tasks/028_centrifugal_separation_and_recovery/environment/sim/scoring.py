"""Score the centrifuge protocol from native contacts, locks and material state."""

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from model.apparatus import BASE
from simbench.config.task_config import load_task_config

STEPS = (
    "tare_balance","resuspend","reweigh","seat_sample","close_lid","start_cycle","finish_cycle",
    "open_lid","unload_tube","remove_cap","aspirate","dispense","eject_tip","return_pipettor",
    "reseal_sample","recover_sample","close_apparatus",
)


class Checks:
    def __init__(self, apparatus):
        self.a = apparatus
        self.native = apparatus.mechanics
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.wash_error_ml = task.relative_tolerance_for(apparatus.process.p["wash_volume_ml"])
        self.retained_error_ml = task.relative_tolerance_for(apparatus.process.p["retained_supernatant_ml"])
        self.closure = self.native.closures["Tube1"]
        self.previous = {}
        self.fingers = [arm[key] for arm in apparatus.meta["robot"]["arms"].values()
                        for key in ("left_finger", "right_finger")]
        self.timers = {key: 0 for key in STEPS}
        self.completed = {}
        self.latest = {key: {} for key in STEPS}
        self.hz = 24

    def event(self, component, after=0.):
        return next((row for row in reversed(self.native.records)
                     if row["component"] == component and row["seconds"] >= after), None)

    def supported(self, body, support):
        return any(body in pair and any(path == support or path.startswith(support + "/") for path in pair)
                   and self.native.time - values["last_time_s"] < .1
                   for pair, values in self.native.contacts.items())

    def released(self, *bodies):
        return not any(self.native.contact(body, finger, recent=True)["samples"]
                       for body in bodies for finger in self.fingers)

    def seats(self):
        values = []
        for name, index in (("Tube1", 1), ("Tube2", 7)):
            current, target = self.a.world(BASE + name), self.a.rotor_seat(index)
            gap = float(np.linalg.norm(current[:3, 3] - target[:3, 3]))
            tilt = math.degrees(math.acos(float(np.clip(current[:3, 2] @ target[:3, 2], -1, 1))))
            values.append(dict(tube=name, slot=index, position_error_m=gap, axis_error_deg=tilt,
                               sealed=self.native.closures[name].sealed))
        return (all(row["position_error_m"] < .002 and row["axis_error_deg"] < 2.
                    and row["sealed"] for row in values), values)

    def stable(self, name, pose):
        old = self.previous.get(name)
        self.previous[name] = pose
        return (old is not None and np.linalg.norm(pose[:3, 3] - old[:3, 3]) * self.hz < .005
                and Rotation.from_matrix(old[:3, :3].T @ pose[:3, :3]).magnitude() * self.hz < .1)

    def thread_turn(self, opened):
        if not self.closure.history:
            return None, False
        row = self.closure.history[-1]
        angle = abs(math.degrees(row["angle_rad"]))
        travel = abs(row["axial_m"])
        return row, row["opened"] == opened and 535 < angle < 545 and abs(travel - self.a.cap_travel) < .0002

    def record(self, key, valid, hold, time_s, evidence, *, dynamic=False):
        self.timers[key] = self.timers[key] + 1 if valid else 0
        measured = dict(evidence)
        measured.update(sim_time_s=time_s, stable_s=self.timers[key] / self.hz,
                        status="passed" if valid else "failed")
        self.latest[key] = measured
        required = max(1, math.ceil(hold * self.hz))
        if self.timers[key] >= required:
            row = dict(measured, condition_duration_s=self.timers[key] / self.hz)
            if dynamic:
                self.completed[key] = row
            else:
                self.completed.setdefault(key, row)
        elif dynamic:
            self.completed.pop(key, None)

    def result(self):
        checks = {}
        for key in STEPS:
            passed = key in self.completed
            evidence = self.completed.get(key, self.latest[key])
            if not passed and evidence.get("status") != "failed":
                evidence = {**evidence, "status": "failed"}
            checks[key] = {"passed": passed, "evidence": evidence}
        return {
            "scoring_policy": "independent_progress",
            "success": all(row["passed"] for row in checks.values()),
            "scoring_checks": checks,
        }

    def observe(self, tick):
        a, n = self.a, self.native
        p, process = a.process.p, a.process
        contents = process.tubes["tube_1"].contents
        sample = a.world(BASE + "Tube1")
        tool = a.world(a.tool)
        sample_stable = self.stable("tube", sample)
        tool_stable = self.stable("tool", tool)
        body, cap = BASE + "Tube1/Body", BASE + "Tube1/Cap"
        angle = n.angle()
        dose = p["wash_volume_ml"]
        time_s = (tick // 10) / self.hz

        tare = self.event("TareButton")
        display = n.last_balance_display
        tare_valid = (tare is not None and tare["samples"] > 0 and n.balance_tared
                      and display is not None and abs(display) <= .01)
        self.record("tare_balance", tare_valid, 0., time_s, dict(button=tare, display_g=display))

        cycles = process.tubes["tube_1"].rock_half_cycles
        resuspend_valid = self.closure.sealed and cycles >= 2 * p["resuspension_cycles"]
        resuspend_evidence = dict(
            half_cycles=cycles, suspended_g=contents.suspended_g, pellet_g=contents.pellet_g,
            sealed=self.closure.sealed,
        )
        self.record("resuspend", resuspend_valid, 0., time_s, resuspend_evidence)

        row = process.balance_readings.get("tube_1")
        reference = n.tube_mass_g("Tube2")
        resuspended = self.completed.get("resuspend")
        resuspended_at = resuspended["sim_time_s"] if resuspended else None
        weighed_after_rocking = (
            row is not None and resuspended_at is not None
            and row["seconds"] - row["stable_s"] >= resuspended_at - 1e-6
        )
        reweigh_valid = (weighed_after_rocking and abs(row["mass_g"] - reference) <= p["balance_tolerance_g"])
        self.record("reweigh", reweigh_valid, 0., time_s, dict(
            balance=row, counterweight_g=reference, weighed_after_rocking=weighed_after_rocking,
        ))

        seated, geometry = self.seats()
        seat_valid = (seated and self.supported(body, BASE + "Centrifuge/Rotor")
                      and self.released(body, cap))
        self.record("seat_sample", seat_valid, 0., time_s, dict(tubes=geometry))

        seat = self.completed.get("seat_sample")
        close_event = self.event("LidClose", seat["sim_time_s"] - 1e-6) if seat else None
        close_valid = (seated and close_event is not None and abs(angle) < .15 and n.lid_closed_state)
        self.record("close_lid", close_valid, 0., time_s,
                    dict(tubes=geometry, lid_deg=angle, lid_contact=close_event))

        close = self.completed.get("close_lid")
        start_event = self.event("StartButton", close["sim_time_s"] - 1e-6) if close else None
        mass_difference = abs(n.tube_mass_g("Tube1") - n.tube_mass_g("Tube2"))
        start_valid = (seated and start_event is not None and process.running
                       and process.last_rpm == p["centrifuge_program"]["speed_rpm"]
                       and n.lid_closed_state and abs(angle) < 1
                       and mass_difference <= p["balance_tolerance_g"])
        self.record("start_cycle", start_valid, 0., time_s, dict(
            tubes=geometry, lid_deg=angle, start=start_event,
            mass_difference_g=mass_difference, rpm=process.last_rpm,
        ))

        elapsed = process.hold_s
        completed_runs = [run for run in process.completed_runs if run.get("executed_in_episode")]
        finish_valid = (seated and len(completed_runs) == 1
                        and elapsed >= p["centrifuge_program"]["hold_s"]
                        and not process.running and process.last_rpm == 0
                        and abs(angle) < 1 and n.lid_closed_state)
        self.record("finish_cycle", finish_valid, 0., time_s, dict(
            tubes=geometry, lid_deg=angle, cycle_seconds=elapsed,
            rpm=process.last_rpm, completed_runs=completed_runs,
        ))

        finish = self.completed.get("finish_cycle")
        finish_at = finish["sim_time_s"] - 1e-6 if finish else float("inf")
        open_button = self.event("OpenButton", finish_at)
        lid_open = self.event("LidOpen", finish_at)
        open_valid = (finish is not None and open_button is not None and lid_open is not None
                      and angle <= -94 and not n.lid_closed_state)
        self.record("open_lid", open_valid, 0., time_s,
                    dict(button=open_button, lid_contact=lid_open, lid_deg=angle))

        for key in ("unload_tube", "recover_sample"):
            target = a.rack_pose("Tube1", key == "recover_sample")
            error = float(np.linalg.norm(sample[:3, 3] - target[:3, 3]))
            rack_supported = self.supported(body, BASE + "Rack")
            cycle_done = finish is not None and time_s >= finish["sim_time_s"]
            valid = (cycle_done and self.closure.sealed and error < .002 and rack_supported
                     and sample_stable and self.released(body, cap))
            hold = p["observation_s"] if key == "recover_sample" else .25
            self.record(key, valid, hold, time_s, dict(
                rack_error_m=error, supported=rack_supported, sealed=self.closure.sealed,
                completed_cycle=cycle_done,
            ))

        remove_row, turned_open = self.thread_turn(True)
        cap_supported = any(cap in pair and all(not path.startswith("/World/DualArm/") for path in pair)
                            and body not in pair and n.time - values["last_time_s"] < .1
                            for pair, values in n.contacts.items())
        remove_valid = (finish is not None and turned_open and self.closure.state == "free"
                        and cap_supported and self.released(cap))
        self.record("remove_cap", remove_valid, 0., time_s,
                    dict(thread=remove_row, supported=cap_supported))

        aspirated = next((event for event in reversed(n.process_events)
                          if event["component"] == "Aspiration"), None)
        aspirate_valid = (aspirated is not None and aspirated["source"] == "tube_1"
                          and abs(aspirated["amount_ml"] - dose) <= self.wash_error_ml + 1e-12
                          and n.fitted_tip is not None)
        self.record("aspirate", aspirate_valid, 0., time_s,
                    dict(aspiration=aspirated, tip_ml=process.tip.carrier_ml))

        transferred = sum(event["amount_ml"] for event in n.actual_transfers
                          if event["source"] == "tube_1" and event["destination"] == "waste")
        recovery_fraction = contents.pellet_g / max(process.tubes["tube_1"].initial_solids_g, 1e-10)
        spill = process.contents("spill").carrier_ml
        retained = p["retained_supernatant_ml"]
        dispense_valid = (
            abs(transferred - dose) <= self.wash_error_ml + 1e-12
            and abs(contents.carrier_ml - retained) <= self.retained_error_ml + 1e-12
            and recovery_fraction >= p["minimum_final_recovery_fraction"] and spill < .01
        )
        self.record("dispense", dispense_valid, 0., time_s, dict(
            waste_transfer_ml=transferred, liquid_left_ml=contents.carrier_ml,
            pellet_recovery=recovery_fraction, spill_ml=spill,
        ))

        eject = self.event("TipEjection")
        pull = eject["press_fit_release"] if eject is not None else None
        eject_valid = (pull is not None and n.fitted_tip is None
                       and n.tip_containment(eject["tip"])["inside"]
                       and eject["button_contact"]["samples"] > 0
                       and eject["container_contact"]["samples"] > 0
                       and pull["axial_m"] >= n.tip_parameters["release_travel_m"]
                       and pull["sleeve_axial_force_n"] >= .98 * n.tip_parameters["maximum_resistance_n"])
        self.record("eject_tip", eject_valid, 0., time_s, dict(ejection=eject))

        datum = np.r_[a.tool_profile["grip_center_m"], 1.]
        grip_distance = float(np.linalg.norm((tool @ datum - a.tool_home @ datum)[:3]))
        grip_angle = Rotation.from_matrix(a.tool_home[:3, :3].T @ tool[:3, :3]).magnitude()
        stand = a.tool.rsplit("/", 1)[0] + "/Stand"
        tool_supported = self.supported(a.tool + "/Body", stand)
        return_valid = (n.fitted_tip is None and grip_distance < .001
                        and grip_angle < np.deg2rad(2.) and tool_stable and tool_supported
                        and self.released(*(a.tool + "/" + part for part in ("Body", "Plunger", "Ejector"))))
        self.record("return_pipettor", return_valid, p["observation_s"], time_s, dict(
            grip_datum_error_m=grip_distance, angle_error_deg=math.degrees(grip_angle),
            supported=tool_supported,
        ))

        seal_row, turned_closed = self.thread_turn(False)
        reseal_valid = turned_closed and self.closure.sealed
        self.record("reseal_sample", reseal_valid, 0., time_s,
                    dict(thread=seal_row, sealed=self.closure.sealed))

        recovery = self.completed.get("recover_sample")
        lid_event = self.event("LidClose", recovery["sim_time_s"] - 1e-6) if recovery else None
        hands_off = (self.released(body, cap) and not any(
            n.contact(BASE + "Centrifuge/Lid", finger, recent=True)["samples"] for finger in self.fingers
        ))
        recovery_pose = a.rack_pose("Tube1", recovery=True)
        recovery_error = float(np.linalg.norm(sample[:3, 3] - recovery_pose[:3, 3]))
        recovery_supported = self.supported(body, BASE + "Rack")
        close_valid = (recovery is not None and lid_event is not None and n.lid_closed_state
                       and abs(angle) < .15 and hands_off and self.closure.sealed
                       and recovery_supported and recovery_error < .002)
        self.record("close_apparatus", close_valid, p["observation_s"], time_s, dict(
            lid_deg=angle, lid_contact=lid_event, hands_off=hands_off,
            recovery_slot_error_m=recovery_error, supported=recovery_supported,
            sealed=self.closure.sealed,
        ), dynamic=True)
