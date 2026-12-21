"""Score actual wiring, bridge measurements and shutdown independently."""
import numpy as np
from scipy.spatial.transform import Rotation

from .cell import transform
from .process import seating
from .scene import GRIP, HAND, LEADS, PARK_DEPTH, interface

STEPS = (*LEADS.keys(), "power_on", "coarse", "fine", "record", "power_off", "reset_coarse",
         "return_P1", "return_P2")


class Judge:
    def __init__(self, cell, process):
        self.cell = cell
        self.p = process
        self.options = cell.config["execution"]
        self.events = {}
        self.started = {}
        self.observed = {}
        self.visual_reading = None
        self.red_port_plugs = {}
        self.fine_before_reset = None
        self.fine_at_shutdown = None

    @property
    def reading(self):
        if "readout" in self.cell.config:
            return self.visual_reading
        return self.p.recorded

    def submit_visual_reading(self, observation):
        if self.visual_reading is not None:
            raise RuntimeError("A wrist reading has already been submitted")
        p = self.p
        reference = float(p.circuit["unknown_ohm"])
        tolerance = float(self.cell.config["readout"]["tolerance_ohm"])
        estimate = observation["measured_ohm"]
        error = abs(estimate - reference)
        reasons = []
        if not p.valid or p.fine_duration < self.options["trim_hold_s"]:
            reasons.append("Bridge null was not stable at the wrist observation")
        physical_digits = {**interface("Adjust")["preset_digits"],
                           "10":p.digits["Coarse"], "1":p.digits["Fine"]}
        if (observation["decade_digits"] != physical_digits or
                abs(observation["comparison_ohm"] - p.comparison) > 1e-6):
            reasons.append("Visual digits disagreed with the physical box setting")
        if not np.isfinite(error) or error > tolerance:
            reasons.append("Resistance was outside the acceptance tolerance")
        self.visual_reading = {
            **observation, "time_s":self.cell.seconds, "reference_ohm":reference,
            "absolute_error_ohm":error, "tolerance_ohm":tolerance, "accepted":not reasons,
            "physical_decade_digits":physical_digits,
            "reasons":reasons, "residual_uA":p.current*1e6, "continuous_null_s":p.fine_duration,
            "coarse_deg":p.coarse, "fine_deg":p.fine,
        }
        self.update(self.cell.poses())

    def passed(self, name):
        return name in self.events

    def parking(self, key, pose, hand):
        depth, offset, angle = seating(self.cell.parking[key],pose)
        grip = transform(pose,GRIP)
        released = np.linalg.norm(hand[:3] + Rotation.from_quat(hand[3:]).apply(
            [0.,0.,self.options["tool_pad_z_m"]]) - grip) > .027
        return bool(PARK_DEPTH[0] < depth < PARK_DEPTH[1] and offset < .00075 and angle < 4.5 and released), {
            "parking_depth_m":depth,"radial_error_m":offset,"axis_error_deg":angle,"hand_released":bool(released)}

    def measured_seat(self,key):
        d, alignment, angle = self.p.seat[key]
        return {"socket": LEADS[key][2], "plug": self.p.plug_at_port[key],
                "depth_m": d, "radial_error_m": alignment, "axis_error_deg": angle,
                "electrical_contact": self.p.electrical_contacts[key],
                "fully_seated": self.p.mechanically_seated[key]}

    def _credit(self, step, valid, evidence, hold_s=0., *, final_required=False):
        self.observed[step] = evidence
        if not valid:
            self.started.pop(step, None)
            if final_required:
                self.events.pop(step, None)
            return
        at = self.cell.seconds
        since = self.started.setdefault(step, at)
        if at - since >= hold_s:
            self.events.setdefault(step, (at, evidence))

    def update(self, poses):
        p = self.p
        hand = self.cell.pose(HAND)
        pad = transform(hand, [0., 0., self.options["tool_pad_z_m"]])
        for port in LEADS:
            plug = p.plug_at_port[port]
            seated = p.electrical_contacts[port]
            clearance = float(np.linalg.norm(pad - transform(poses[plug], GRIP)))
            if self.observed.get(port, {}).get("plug") != plug:
                self.started.pop(port, None)
            self._credit(port, seated and not p.power and clearance > .025,
                         {**self.measured_seat(port), "tool_clearance_m": clearance}, .16)
            if seated and port in ("RedA", "RedB"):
                other_port = "RedB" if port == "RedA" else "RedA"
                if self.red_port_plugs.get(other_port) == plug:
                    del self.red_port_plugs[other_port]
                self.red_port_plugs[port] = plug

        self._credit("power_on", p.on is not None, p.on)
        hold = self.options["trim_hold_s"]
        self._credit("coarse", p.valid and p.coarse_duration >= hold and abs(p.fine) < .8,
                     {"current_uA": p.current * 1e6, "coarse_deg": p.coarse,
                      "decade_digit": p.digits["Coarse"], "needle_deg": self.cell.reading("Needle"),
                      "continuous_s": p.coarse_duration})
        self._credit("fine", p.valid and p.fine_duration >= hold and p.fine > .8,
                     {"current_uA": p.current * 1e6, "fine_deg": p.fine,
                      "decade_digit": p.digits["Fine"], "needle_deg": self.cell.reading("Needle"),
                      "continuous_s": p.fine_duration})
        reading = self.reading
        accepted = bool(reading and reading.get("accepted", True))
        self._credit("record", accepted, reading)
        self._credit("power_off", p.off is not None and not p.power, p.off)

        if p.digits["Coarse"] > 0:
            self.fine_before_reset = p.fine
        if p.off is not None and self.fine_at_shutdown is None:
            self.fine_at_shutdown = p.fine
        fine_reference = (reading["fine_deg"] if accepted else self.fine_at_shutdown
                          if self.fine_at_shutdown is not None else self.fine_before_reset)
        fine_preserved = (fine_reference is not None
                          and abs(p.fine - fine_reference) <= self.options["dial_accept_deg"])
        self._credit("reset_coarse", self.fine_before_reset is not None and not p.power
                     and p.coarse <= self.options["coarse_reset_deg"] and fine_preserved,
                     {"coarse_deg": p.coarse, "coarse_previously_adjusted": self.fine_before_reset is not None,
                      "fine_deg": p.fine, "fine_reference_deg": fine_reference,
                      "fine_preserved": fine_preserved, "supply_output": p.power},
                     .18, final_required=True)

        for port, step in (("RedA", "return_P1"), ("RedB", "return_P2")):
            plug = self.red_port_plugs.get(port)
            evidence = {"socket": LEADS[port][2], "plug": plug, "supply_output": p.power}
            valid = False
            if plug:
                parked, parking = self.parking(plug, poses[plug], hand)
                depth = p.seat_candidates[port, plug][0]
                valid = parked and not p.power and depth < 0.
                evidence.update(parking, socket_depth_m=depth)
            if self.observed.get(step, {}).get("plug") != plug:
                self.started.pop(step, None)
                self.events.pop(step, None)
            self._credit(step, valid, evidence, .18, final_required=True)

    def verdict(self):
        checks = {}
        for step in STEPS:
            time_s, passed_evidence = self.events.get(step, (None, None))
            passed = time_s is not None
            evidence = dict(passed_evidence or self.observed.get(step) or {})
            if step in ("BlackA", "BlackB"):
                still_connected = self.p.electrical_contacts[step]
                passed = passed and still_connected
                evidence["electrical_contact_at_end"] = still_connected
            evidence.update(status="passed" if passed else "failed", time_s=time_s)
            checks[step.lower()] = {"passed": passed, "evidence": evidence}
        return {"success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
