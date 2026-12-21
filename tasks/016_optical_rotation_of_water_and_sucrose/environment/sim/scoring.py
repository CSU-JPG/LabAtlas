"""Score individual openings, sample exchanges and stable optical readings."""

import math
from model.instrument_frames import CELLS,LID
from simbench.workcell.native_session import OrderedChecks

IDS=("open_for_water","lift_water","seat_water","close_with_water","press_zero","read_water_blank",
     "reopen_for_exchange","return_water","lift_sucrose","seat_sucrose","close_with_sucrose",
     "start_measurement","read_sucrose")

class Checks:
    def __init__(self,spec,initial):
        self.trackers = {key: OrderedChecks((key,)) for key in IDS}
        self.exchange_contact = False
        self.water_used = False
        self.spec=spec
        self.initial={k:v.copy() for k,v in initial.items()}
        self.lid_contact=False

    def observe(self,tick,w):
        if all(tracker.current is None for tracker in self.trackers.values()):
            return
        spec=self.spec
        p=w.process
        angle=w.angle
        cover=float(w.contact.force("/Hand/",LID))
        self.lid_contact |= cover > .08
        forces={n:float(w.contact.force("/Hand/",path)) for n,path in CELLS.items()}
        lift={n:float(x[2]-self.initial[n][2]) for n,x in w.positions.items()}
        lifted={n: lift[n]>.025 and w.level[n] and forces[n]>.08 for n in CELLS}
        measuring=p.pending[0] if p.pending else None
        events={name for _,name in p.events}
        opened=angle>=spec["minimum_open_deg"]
        water=w.seats["Water"]=="chamber"
        sucrose=w.seats["Sucrose"]=="chamber"
        water_home=w.seats["Water"]=="saddle" and forces["Water"]<.04
        evidence=dict(lid_angle_deg=angle,samples=w.seats.copy(),cell_lift_m=lift,hand_force_n=forces,
                      lid_contact_n=cover,optical_events=list(sorted(events)),water_deg=p.zero,sucrose_deg=p.result)
        self.water_used |= water
        self.exchange_contact |= cover > .08 and p.zero is not None
        for key, tracker in self.trackers.items():
            if tracker.current is None:
                continue
            check_evidence = evidence.copy()
            hold=0.
            if key == IDS[0]:
                valid=opened and self.lid_contact
            elif key == IDS[1]:
                valid=opened and lifted["Water"]
            elif key == IDS[2]:
                valid=opened and water and forces["Water"]<.04
            elif key == IDS[3]:
                valid=w.closed and water
                hold=.12
            elif key == IDS[4]:
                valid=w.closed and water and measuring=="Zero"
            elif key == IDS[5]:
                valid=w.closed and water and p.zero is not None and abs(p.zero)<=.05
                hold=.14
            elif key == IDS[6]:
                valid=opened and self.exchange_contact
            elif key == IDS[7]:
                valid=opened and water_home and self.water_used
            elif key == IDS[8]:
                valid=opened and lifted["Sucrose"]
            elif key == IDS[9]:
                valid=opened and sucrose and forces["Sucrose"]<.04
            elif key == IDS[10]:
                valid=w.closed and sucrose and water_home
                hold=.12
            elif key == IDS[11]:
                valid=w.closed and sucrose and water_home and measuring=="Start"
                hold=.06
            else:
                gap=w.screen_clearance()
                valid=w.closed and sucrose and water_home and p.result is not None and math.isfinite(p.result) and gap>=.035
                hold=.30
                check_evidence.update(screen_hand_clearance_m=gap,difference_deg=round(p.result-p.zero,2) if p.result is not None and p.zero is not None else None)
            tracker.update(bool(valid), hold, tick, **check_evidence)

    def result(self):
        checks = {key: tracker.result()["scoring_checks"][key] for key, tracker in self.trackers.items()}
        return {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
