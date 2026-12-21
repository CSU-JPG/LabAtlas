"""Check physical setup, timed runs, and the measured flow comparison."""

import numpy as np

from model.process import ENCODER, MIN_EMISSION_RPM
from model.robot import PALMS
from model.scene import CUPS
from simbench.workcell.native_session import OrderedChecks

IDS=("position_a","set_low_speed","start_a","read_a","park_a","position_b",
     "set_high_speed","start_b","compare_volume")


class Checks:
    def __init__(self,pump,config,hz):
        self.hz = hz
        self.trackers = {key: OrderedChecks((key,), hz) for key in IDS}
        self.moved_a = False
        self.p=pump
        self.readout=np.asarray(config["environment"]["workspace_origin_m"])+config["layout"]["readout_m"]

    def complete_run(self,index):
        p=self.p
        if len(p.runs) != index + 1 or p.end is not None:
            return False
        r=p.runs[index]
        span=r["stop_s"]-r["start_s"]
        return (abs(span-p.cfg["duration_s"])<2/self.hz and r["collection_s"][index]>=span-2/self.hz
                and all(r[k] is not None for k in ("key_released_s","first_rotor_s","first_exit_s","first_arrival_s","last_arrival_s"))
                and r["start_s"]<r["first_rotor_s"]<r["first_exit_s"]<r["first_arrival_s"]
                and r["last_arrival_s"]>=r["first_arrival_s"] and r["volume_ml"][index] > 0
                and not p.airborne and p.actual_rpm <= MIN_EMISSION_RPM and p.spill < .025)

    def observe(self,tick,state,contact):
        if all(tracker.current is None for tracker in self.trackers.values()):
            return
        p=self.p
        cups=[bool(p.accepting(state[path])) for path in CUPS]
        released=[contact.force("/Hand/",path)<.06 for path in CUPS]
        clear=all(np.linalg.norm(state[path][0]-p.outlet)>.11 for path in PALMS.values())
        distance_a = np.linalg.norm(state[CUPS[0]][0] - self.readout)
        self.moved_a |= bool(cups[0] and distance_a >= .008)
        for key, tracker in self.trackers.items():
            if tracker.current is None:
                continue
            rate="low" if key in IDS[:4] else "high"
            low,high=p.cfg[rate+"_rpm"]
            recent_encoder=float(contact.force("/Hand/",ENCODER))
            evidence=dict(cylinders_under_outlet=cups,cylinder_volumes_ml=p.volumes.tolist(),setpoint_rpm=float(p.rpm),
                          rotor_rpm=float(p.actual_rpm),spill_ml=float(p.spill),runs=len(p.runs),
                          encoder_force_n=recent_encoder,hands_clear=bool(clear))
            hold=0.
            if key == "position_a":
                valid=cups[0] and released[0] and not p.runs
            elif key in {"set_low_speed","set_high_speed"}:
                valid=low<=p.rpm<=high and cups[rate=="high"] and p.end is None
            elif key in {"start_a","start_b"}:
                i=int(rate=="high")
                valid=len(p.runs)==i+1 and p.end is not None and cups[i] and low<=p.runs[-1]["setpoint_rpm"]<=high
            elif key == "read_a":
                valid=self.complete_run(0) and clear and cups[0]
            elif key == "park_a":
                point,rotation,_=state[CUPS[0]]
                error=float(np.linalg.norm(point-self.readout))
                valid=self.moved_a and error<.008 and rotation[2,2]>.996 and released[0]
                evidence["readout_position_error_m"]=error
            elif key == "position_b":
                valid=cups[1] and released[1] and p.volumes[1]<.025
            else:
                valid=self.complete_run(1) and clear and cups[1]
                if len(p.runs) == 2:
                    a, b = (float(run["volume_ml"][i]) for i, run in enumerate(p.runs))
                    evidence["run_volumes_ml"] = [a, b]
                    evidence["volume_difference_ml"] = b - a
            if key in {"start_a","read_a","start_b","compare_volume"} and p.runs:
                evidence["run"]={k: ([float(x) for x in v] if isinstance(v,list) else
                                    v.item() if isinstance(v,np.generic) else v) for k,v in p.runs[-1].items()}
            tracker.update(bool(valid), hold, tick, **evidence)

    def result(self):
        checks = {name: tracker.result()["scoring_checks"][name] for name, tracker in self.trackers.items()}
        return {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
