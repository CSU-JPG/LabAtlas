"""Compute the electrical process from the measured seating and control travel."""
import math

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .scene import AXIS, LEADS, PIN, WORLD


def bridge_current(v, left_top, left_bottom, unknown, adjusted, coil):
    # Thévenin equivalent across G+ and the right midpoint, including meter load.
    vl = v * left_bottom / (left_top + left_bottom)
    vr = v * adjusted / (unknown + adjusted)
    resistance = (left_top * left_bottom / (left_top + left_bottom)
                  + unknown * adjusted / (unknown + adjusted) + coil)
    return (vl - vr) / resistance


LEAD_PAIRS = (("RedA", "RedB"), ("BlackA", "BlackB"))
MIN_CONTACT_DEPTH_M = .010


def pin_alignment(pose):
    rotation = Rotation.from_quat(pose[3:])
    tip = pose[:3] + rotation.apply(PIN)
    axis = rotation.apply(AXIS)
    angle = math.degrees(math.acos(float(np.clip(-axis[2], -1., 1.))))
    return tip, angle


def seat_alignment(mouth, tip, angle):
    lateral = math.hypot(tip[0] - mouth[0], tip[1] - mouth[1])
    return float(mouth[2] - tip[2]), lateral, angle


def seating(mouth, pose):
    return seat_alignment(mouth, *pin_alignment(pose))


def is_seated(seat, depth_min, depth_max, radial_max, angle_max):
    depth, lateral, angle = seat
    return depth_min <= depth <= depth_max and lateral <= radial_max and angle <= angle_max


def assign_plugs(terminals, poses, limits):
    alignments = {plug: pin_alignment(poses[plug]) for plug in LEADS}
    candidates = {}
    assignments = {}
    dmin, dmax = limits["seated_depth_m"]
    radial, angle = limits["pin_axis_offset_m"], limits["pin_axis_error_deg"]

    def rank(port_plug_pairs):
        seats = [candidates[key] for key in port_plug_pairs]
        return (sum(is_seated(seat, MIN_CONTACT_DEPTH_M, dmax, radial, angle) for seat in seats),
                sum(is_seated(seat, dmin, dmax, radial, angle) for seat in seats),
                -sum(seat[1] for seat in seats))

    for pair in LEAD_PAIRS:
        for port in pair:
            mouth = terminals["Board", LEADS[port][2]]
            for plug in pair:
                candidates[port, plug] = seat_alignment(mouth, *alignments[plug])
        normal = tuple(zip(pair, pair))
        reversed_ends = tuple(zip(pair, reversed(pair)))
        assignments.update(max((normal, reversed_ends), key=rank))
    return assignments, candidates


class Process:
    def __init__(self, cell, config, prewire):
        self.cell = cell
        self.config = config
        self.circuit = config["circuit"]
        self.exec = config["execution"]
        self.prewire = prewire
        self.prewire_ok = all(terminal["engaged"] for values in prewire.values() for terminal in values)
        self.power = False
        self.valid = False
        self.current = 0.
        self.raw = 0.
        self.on = self.off = self.recorded = None
        self.pressed = set()
        self.buttons = ["PowerOn"]
        if "readout" not in config and "Record" in cell.controls:
            self.buttons.append("Record")
        self.seat = {}
        self.coarse_since = self.fine_since = None
        self.coarse = self.fine = 0.
        self.voltage = 0.
        self.comparison = self.circuit["preset_comparison_ohm"]
        self.digits = {"Coarse":0,"Fine":0}
        self.detents = {name:UsdPhysics.DriveAPI(cell.stage.GetPrimAtPath(
            WORLD+"/Adjust/"+cell.controls[name]["prim"]),"angular").GetTargetPositionAttr()
            for name in self.digits}
        self.meter = cell.stage.GetPrimAtPath(WORLD + "/Meter")
        self.needle_drive = UsdPhysics.DriveAPI(cell.stage.GetPrimAtPath(WORLD + "/Meter/Physics/NeedleJoint"),
                                               "angular").GetTargetPositionAttr()
        self.supply = cell.stage.GetPrimAtPath(WORLD + "/Supply")
        self.screen_on=UsdGeom.Imageable(cell.stage.GetPrimAtPath(WORLD+"/Supply/DisplayOn"))
        self.screen_off=UsdGeom.Imageable(cell.stage.GetPrimAtPath(WORLD+"/Supply/DisplayOff"))
        self.power_attr = self.supply.GetAttribute("bridge:outputEnabled")
        self.current_attr = self.meter.GetAttribute("bridge:currentA")
        self.valid_attr = self.meter.GetAttribute("bridge:measurementValid")

    def drive_display(self):
        full_scale=self.circuit["meter_full_scale_uA"]*1e-6
        self.needle_drive.Set(float(np.clip(-45.25*self.current/full_scale,-45.25,45.25)))
        self.current_attr.Set(self.current)
        self.valid_attr.Set(self.valid)

    def update(self, poses):
        at, i = self.cell.seconds, self.exec
        self.plug_at_port, self.seat_candidates = assign_plugs(self.cell.terminals, poses, i)
        self.seat = {port: self.seat_candidates[port, plug] for port, plug in self.plug_at_port.items()}
        dmin, dmax = i["seated_depth_m"]
        radial, angle = i["pin_axis_offset_m"], i["pin_axis_error_deg"]
        self.mechanically_seated = {
            port: is_seated(seat, dmin, dmax, radial, angle) for port, seat in self.seat.items()
        }
        self.electrical_contacts = {
            port: is_seated(seat, MIN_CONTACT_DEPTH_M, dmax, radial, angle)
            for port, seat in self.seat.items()
        }
        electrically_seated = all(self.electrical_contacts.values())
        travels={name:self.cell.reading(name) for name in self.buttons}
        pressed={name for name,travel in travels.items() if
                 travel>=self.cell.controls[name]["threshold_m"]}
        edges=pressed-self.pressed
        self.pressed=pressed
        if "PowerOn" in edges:
            if self.power:
                self.power=False
                self.off={"time_s":at,"travel_m":travels["PowerOn"]}
                self._lamp(False)
            elif self.prewire_ok and electrically_seated and self.on is None:
                self.power=True
                self.on={"time_s":at,"travel_m":travels["PowerOn"]}
                self._lamp(True)

        self.coarse,self.fine=(float(np.clip(self.cell.reading(name),0.,300.))
                              for name in ("Coarse","Fine"))
        for name,reading in (("Coarse",self.coarse),("Fine",self.fine)):
            step=self.cell.controls[name]["step_deg"]
            position=round(reading/step)
            if position!=self.digits[name]:
                self.digits[name]=position
                self.detents[name].Set(float(-step*position))
        self.comparison=(self.circuit["preset_comparison_ohm"]
                         +self.circuit["coarse_step_ohm"]*self.digits["Coarse"]
                         +self.circuit["fine_step_ohm"]*self.digits["Fine"])
        self.valid=bool(self.power and self.prewire_ok and electrically_seated)
        rt, rb = self.circuit["ratio_ohms"]
        unknown = self.circuit["unknown_ohm"]
        v, imax = self.circuit["source_V"], self.circuit["current_limit_A"]
        coil = self.circuit["meter_ohm"] + self.circuit["meter_protection_ohm"]
        if self.valid:
            ideal = bridge_current(v,rt,rb,unknown,self.comparison,coil)
            left_mid = v * rb / (rt + rb) - ideal * rt * rb / (rt + rb)
            right_mid = (v * self.comparison / (unknown + self.comparison)
                         + ideal * unknown * self.comparison / (unknown + self.comparison))
            draw = (v - left_mid) / rt + (v - right_mid) / unknown
            self.voltage = v * min(1., imax / draw)
            self.raw = ideal * self.voltage / v
        else:
            self.voltage = v if self.power else 0.
            self.raw = 0.
        self.current += -math.expm1(-self.cell.dt/.095) * (self.raw-self.current)
        current_uA = self.current * 1e6
        raw_uA = self.raw * 1e6
        band = i["coarse_current_uA"]
        aligned=lambda name,reading: abs(reading-self.digits[name]*self.cell.controls[name]["step_deg"]) <= i["dial_accept_deg"]
        parked=aligned("Coarse",self.coarse) and aligned("Fine",self.fine)
        self.coarse_since = self._since(
            self.valid and parked and all(band[0] <= value <= band[1] for value in (current_uA, raw_uA)),
            self.coarse_since, at)
        self.fine_since = self._since(
            self.valid and parked and max(abs(current_uA), abs(raw_uA)) <= i["fine_current_uA"], self.fine_since, at)
        if ("Record" in edges and self.fine_duration >= i["trim_hold_s"]
                and self.recorded is None):
            self.recorded = {"time_s": at, "measured_ohm": round(self.comparison*rt/rb, 3),
                             "travel_m": travels["Record"], "residual_uA": current_uA,
                             "continuous_null_s": self.fine_duration,
                             "coarse_deg": self.coarse, "fine_deg": self.fine,
                             "decade_digits": dict(self.digits)}
        if self.cell.tick % 4 == 0:
            self.drive_display()
        return travels

    def _lamp(self, enabled):
        self.power_attr.Set(enabled)
        if enabled:
            self.screen_on.MakeVisible()
            self.screen_off.MakeInvisible()
        else:
            self.screen_on.MakeInvisible()
            self.screen_off.MakeVisible()

    @staticmethod
    def _since(condition, started, at):
        return (at if started is None else started) if condition else None

    @property
    def coarse_duration(self):
        return 0. if self.coarse_since is None else self.cell.seconds - self.coarse_since

    @property
    def fine_duration(self):
        return 0. if self.fine_since is None else self.cell.seconds - self.fine_since

