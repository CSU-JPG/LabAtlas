"""Accumulate independent evidence on the jars and mixer."""

import numpy as np
from model.apparatus import MIXER
from model.robot import PALMS
from simbench.workcell.native_session import OrderedChecks

IDS=("dose_alum","return_dose_cup","seat_test_jar","lower_paddle","start_mixer","rapid_stir",
     "slow_stir","stop_mixer","settle_jars","park_first_paddle","park_second_paddle",
     "set_backlight","observe_flocs")


class Checks:
    def __init__(self,model,doses,bodies,hz):
        self.hz = hz
        self.trackers = {name: OrderedChecks((name,), hz) for name in IDS}
        self.model=model
        self.dose=doses[0]
        self.home=np.asarray(bodies[self.dose][0],dtype=float)
        self.held_s=0.
        self.lift=0.

    def observe(self,tick,body,contact):
        if all(tracker.current is None for tracker in self.trackers.values()):
            return
        p=self.model
        rule=p.cfg
        point, rotation,_=body[self.dose]
        grip=float(contact.force("/Hand/",self.dose))
        self.lift=max(self.lift,float(point[2]-self.home[2]))
        if point[2]-self.home[2]>.014 and grip>.06:
            self.held_s+=1/self.hz
        seat=np.linalg.norm(p.jar_xyz-p.jar_seats,axis=1)
        heights=[float(body[MIXER+"/Station_0"+str(i)][0][2]-p.mixer_xyz[2]) for i in (3,4)]
        clear=all(body[path][0][1]<p.mixer_xyz[1]-.165 for path in PALMS.values())
        doses=rule["dose_ml"]
        tolerance = p.relative_error_tolerance
        dose_error_ml = doses * tolerance
        fast_error_s = rule["rapid_s"] * tolerance
        slow_error_s = rule["slow_s"] * tolerance
        quiet=np.max(np.abs(p.rpm))<rule["stopped_rpm_max"]
        paddles_latched = bool(np.all(p.parked))
        rapid,slow=p.experimental_seconds
        evidence=dict(dose_ml=p.added.tolist(),wall_dose_ml=p.wall_dose.tolist(), spill_ml=p.spilled.tolist(),
                      cup_lift_m=self.lift, cup_held_s=self.held_s, jar_center_errors_mm=(1000*seat).tolist(),
                      paddle_lift_m=heights, measured_rpm=p.rpm.tolist(),speed_setpoint_rpm=float(p.setpoint),
                      rapid_s=float(rapid), slow_s=float(slow), speed_change_requested=bool(p.speed_change_requested),
                      hands_clear=bool(clear), lamp=bool(p.lamp), paddles_latched=paddles_latched,
                      quiet_settling_s=float(p.settling_seconds))
        for key, tracker in self.trackers.items():
            if tracker.current is None:
                continue
            check_evidence = evidence.copy()
            hold=0.
            if key=="dose_alum":
                valid = (abs(p.added[0] - doses) <= dose_error_ml + 1e-12
                         and p.wall_dose[0] >= doses - dose_error_ml - 1e-12
                         and p.spilled[0] <= rule["max_spill_ml"] and self.held_s > .02 and self.lift > .03
                         and abs(p.preloaded[1] - doses) <= dose_error_ml + 1e-12)
            elif key=="return_dose_cup":
                valid=self.lift>.03 and np.linalg.norm(point-self.home)<.018 and rotation[2,2]>.96 and grip<.12
            elif key=="seat_test_jar":
                valid=bool(np.all(seat<.004))
            elif key=="lower_paddle":
                valid=p.loading_rod_seated and all(abs(h)<.004 for h in heights) and bool(np.all(seat<.004))
            elif key=="start_mixer":
                valid = (p.started is not None and bool(np.all(seat < .004))
                         and abs(p.setpoint - rule["rapid_rpm"]) <= rule["rapid_rpm"] * tolerance + 1e-12)
            elif key=="rapid_stir":
                valid = p.speed_change_requested and abs(rapid - rule["rapid_s"]) <= fast_error_s + 1e-9
            elif key=="slow_stir":
                valid = (abs(p.setpoint - rule["slow_rpm"]) <= rule["slow_rpm"] * tolerance + 1e-12
                         and abs(slow - rule["slow_s"]) <= slow_error_s + 1e-9)
            elif key=="stop_mixer":
                valid=p.stopped is not None and quiet
            elif key=="settle_jars":
                valid=p.stopped is not None and quiet and bool(np.all(seat<.004)) and all(abs(h)<.004 for h in heights)
                hold=rule["settling_s"]
            elif key in ("park_first_paddle","park_second_paddle"):
                parked = [i + 3 for i, height in enumerate(heights)
                          if height >= rule["parked_min_m"] and p.parked[i]
                          and contact.force("/Hand/", f"{MIXER}/Station_{i + 3:02d}") < .15]
                valid = len(parked) >= (1 if key == "park_first_paddle" else 2)
                check_evidence["released_parked_stations"] = parked
            elif key=="set_backlight":
                valid=p.lamp and paddles_latched
            else:
                sample,control=[p.settling_state(i) for i in (0,1)]
                valid=p.lamp and quiet and paddles_latched and clear and bool(np.all(seat<.004)) and sample[1]>control[1] and sample[2]>control[2]
                hold=.25
                check_evidence.update(treated_deposit_mm=float(1000*sample[1]),control_deposit_mm=float(1000*control[1]),
                                treated_clarity=float(sample[2]),control_clarity=float(control[2]))
            tracker.update(bool(valid), hold, tick, **check_evidence)

    def result(self):
        checks = {
            name: tracker.result()["scoring_checks"][name]
            for name, tracker in self.trackers.items()
        }
        return {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}

