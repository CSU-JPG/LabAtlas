"""Read the actual mechanical markers, retaining pin and first turning points."""

import numpy as np
from simbench.workcell.native_session import OrderedChecks

IDS=("mark_initial","mark_unwound","release_wheel","observe_bottom","observe_rebound",
     "restore_upper","restore_lower","withdraw_hands")


class Checks:
    def __init__(self, apparatus, hand, cfg, hz):
        self.hz = hz
        self.trackers = {key: OrderedChecks((key,), hz) for key in IDS}
        self.a, self.hand = apparatus, hand
        self.rule = cfg["apparatus"]
        self.start = apparatus.positions-apparatus.origin
        self.initial_angle = apparatus.angle
        self.previous_vz = float(apparatus.velocity[0,2])
        self.pin_touched = False
        self.peak_contact = [0.,0.]
        self.restore_contact = [0.,0.]
        self.released_at = None
        self.flight_interrupted = False
        self.bottom = None
        self.rebound = None

    def observe(self,tick):
        if all(tracker.current is None for tracker in self.trackers.values()):
            return
        a = self.a
        pos = a.positions-a.origin
        z,vz,spin = float(pos[0,2]),float(a.velocity[0,2]),float(a.omega[0,0])
        prior,self.previous_vz = self.previous_vz,vz
        upper,lower = map(float,pos[2:,2])
        pin = float(pos[1,1]-self.start[1,1])
        touch = [float(a.force("/"+p,"/Hand/")) for p in ("Upper","Lower","Pin")]
        rim_touch = float(a.force("/Wheel","/Hand/"))
        floor = z-a.meta["wheel_diameter"]/2
        tol = self.rule["marker_tolerance_m"]
        minimum = self.rule["contact_min_n"]
        hi,lo = float(self.start[0,2]),float(a.dim["wheel_unwound"])
        evidence = dict(axle_height_m=z, axle_vertical_speed_m_s=vz, spin_rad_s=spin,
                        marker_heights_m=[upper,lower], pin_retraction_m=pin,
                        hand_forces_n=touch, wheel_hand_force_n=rim_touch, rim_clearance_m=float(floor))
        t = tick / self.hz
        if self.released_at is not None and self.trackers[IDS[4]].current is not None:
            self.flight_interrupted |= (rim_touch > .10 or a.force("/Wheel", "/Stand") > .12
                                        or (t - self.released_at > .25 and a.force("/Wheel", "/Pin") > .12)
                                        or abs(upper - hi) >= tol or abs(lower - lo) >= tol)
            evidence["flight_interrupted"] = self.flight_interrupted
        for key, tracker in self.trackers.items():
            if tracker.current is None:
                continue
            check_evidence = evidence.copy()
            hold = 0.
            if key == IDS[0]:
                self.peak_contact[0] = max(self.peak_contact[0],touch[0])
                valid = self.peak_contact[0]>=minimum and abs(upper-hi)<tol and pin<.010
            elif key == IDS[1]:
                self.peak_contact[1] = max(self.peak_contact[1],touch[1])
                valid = self.peak_contact[1]>=minimum and abs(lower-lo)<tol and abs(upper-hi)<tol and pin<.010
            elif key == IDS[2]:
                self.pin_touched |= touch[2]>=minimum and max(touch[:2])<.03
                valid = (self.pin_touched and max(touch[:2]) < .03 and abs(upper-hi)<tol and abs(lower-lo)<tol
                         and pin>=.010 and z<hi-.0025 and rim_touch<=.10)
                if valid:
                    self.released_at = t
            elif key == IDS[3]:
                valid = self.released_at is not None and t > self.released_at and not self.flight_interrupted and z < lo+.019 and prior < 0 <= vz and abs(spin)>5
                if valid:
                    self.bottom = (t,z,spin)
            elif key == IDS[4]:
                if self.bottom is None or t <= self.bottom[0]:
                    continue
                if (t-self.bottom[0]>=.6 and a.angle<-.5*self.initial_angle
                        and (self.rebound is None or z>self.rebound[1])):
                    self.rebound=(t,z,spin)
                valid = (not self.flight_interrupted and self.rebound is not None and lo+.12 < self.rebound[1]
                         and z < self.rebound[1]-.0025 and spin>0 and rim_touch<=.10)
                check_evidence.update(first_bottom=list(self.bottom),first_rebound=list(self.rebound) if self.rebound else None)
                hold=.40
            else:
                if self.trackers[IDS[4]].current is not None:
                    continue
                points=self.hand.positions()-a.origin
                dx=np.maximum(abs(points[:,0])-.101,0.)
                dy=np.maximum(abs(points[:,1])-a.meta["wheel_diameter"]/2,0.)
                gap = float(np.min(np.hypot(dx,dy)))
                check_evidence["hand_clearance_m"]=gap
                upper_reset = abs(upper-self.start[2,2])<tol and abs(a.velocity[2,2])<.005
                lower_reset = abs(lower-self.start[3,2])<tol and abs(a.velocity[3,2])<.005
                if key == IDS[5]:
                    self.restore_contact[0]=max(self.restore_contact[0],touch[0])
                    valid=upper_reset and touch[0]<.03 and self.restore_contact[0]>=minimum
                elif key == IDS[6]:
                    self.restore_contact[1]=max(self.restore_contact[1],touch[1])
                    valid=upper_reset and lower_reset and max(touch[:2])<.03 and self.restore_contact[1]>=minimum
                else:
                    valid=(upper_reset and lower_reset
                           and all(force >= minimum for force in self.restore_contact)
                           and max(touch)<.03 and gap>self.rule["transit_clearance_m"])
                    hold=.12
            tracker.update(bool(valid), hold, tick, **check_evidence)

    def result(self):
        checks = {name: tracker.result()["scoring_checks"][name] for name, tracker in self.trackers.items()}
        return {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
