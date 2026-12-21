"""Independent observer for the ten ordered culture-plate task outcomes.

Call update once after each physics step. Coordinates are in the common world
frame, speeds are magnitudes, lengths are metres and angles use radians except
door_deg and door_rate (degrees, positive when opening). Contacts are persistent
measured contacts, including bilateral jaw-pad contacts. Clearance flags and
dish/lid seating are observations of physical geometry, never policy states.
"""
import math


STEPS = (
    "cabinet_pickup", "door_dock", "first_open", "shelf_release",
    "first_closed", "ready_at_w", "second_open", "retrieved_p01",
    "second_closed", "observation_release",
)
CARRY_CONTACTS = {"carry_left_ear", "carry_right_ear"}
HANDLE_CONTACTS = {"door_left_handle", "door_right_handle"}
STATIONS = {"cabinet", "shelf", "observation"}


class TaskState:
    def __init__(self, layout, incubation_s=30.0):
        self.docks = {k:tuple(float(x) for x in layout["docks"][k])
                      for k in ("cabinet", "door", "shelf", "wait", "observation")}
        self.supports = {k:tuple(float(x) for x in layout["supports"][k])
                         for k in ("cabinet", "shelf", "observation")}
        if any(len(v) != 3 or not all(map(math.isfinite, v))
               for v in (*self.docks.values(), *self.supports.values())):
            raise ValueError("docks and supports must contain finite world-frame triples")
        self.grasp_contacts = CARRY_CONTACTS
        self.inverted_shelf = layout.get('require_inverted_shelf',False)
        self.delivery_yaw = math.radians(layout.get('bench_yaw_deg',0))
        self.incubation_s = float(incubation_s)
        self.wait_rate = float(layout.get("incubation_rate_at_w", 1.0))
        hz = float(layout.get("physics_hz", 60))
        if not all(math.isfinite(v) and v > 0 for v in (self.incubation_s, self.wait_rate, hz)):
            raise ValueError("simulation duration, incubation rate and physics frequency must be positive")
        self.max_sample_gap = 1.6 / hz
        self.identity = None
        self.violation = None
        self.last_t = None
        self.step = 0
        self.events = []
        self.hold_from = None
        self.wait_from = None
        self.clock_after_closure = layout.get('incubation_clock_start') == 'first_closure'
        self.wait_elapsed = 0.0
        self.incubation_start = None
        self.ready_at = None
        self.previous_handle_angle = None
        self.gripped_travel = 0.0
        self.free_grasp_lost_at = None
        self.shelf_released = False
        self.withdraw_started = False

    @property
    def score(self):
        return self.step * 10

    @property
    def ready(self):
        return self.ready_at is not None

    def report(self):
        return {"score":self.score, "complete":self.step == len(STEPS), "ready":self.ready,
                "ready_at_s":self.ready_at, "first_closure_at_s":self.incubation_start,
                "incubation_elapsed_s":min(self.incubation_s,self.wait_elapsed),
                "pending":None if self.step == len(STEPS) else STEPS[self.step],
                "sample_identity":list(self.identity) if self.identity else None, "violation":self.violation,
                "events":[dict(e) for e in self.events]}

    def _advance(self,t):
        self.events.append({"step":STEPS[self.step], "t_s":t, "score":self.score+10})
        self.step += 1
        self.hold_from = None
        self.previous_handle_angle = None
        self.gripped_travel = 0.0

    def _held_for(self,condition,t):
        if not condition:
            self.hold_from=None
            return False
        if self.hold_from is None:
            self.hold_from=t
        return t-self.hold_from >= 1.0-1e-9

    def _docked(self,name,s):
        x,y,yaw=s["base_xyyaw"]
        tx,ty,heading=self.docks[name]
        yaw_error=math.remainder(yaw-heading,math.tau)
        return (math.hypot(x-tx,y-ty) <= .045 and abs(yaw_error) <= math.radians(6)
                and abs(s["base_speed"]) <= .015 and abs(s["base_yaw_rate"]) <= .035)

    def _near(self,name,s,xy,z):
        ref=self.supports[name]
        return (math.dist(s["tray_xyz"][:2],ref[:2]) <= xy
                and abs(s["tray_xyz"][2]-ref[2]) <= z)

    def _in_place(self,station,s,contacts):
        # The receiver has 2 mm nominal outline clearance. Allow 1 mm for the
        # compliant support/registration readout and the printed stroke width.
        if station == "observation":
            xy=.003
            yaw_ok=abs(math.remainder(float(s.get("tray_yaw",0))-self.delivery_yaw,math.tau))<=math.radians(2)
        else:
            xy=.012
            yaw_ok=True
        orientation_ok = (not self.inverted_shelf or
                          (s["dish_up_z"] < -math.cos(math.radians(3)) if station=="shelf"
                           else s["dish_up_z"] > math.cos(math.radians(3))))
        return (orientation_ok and contacts & STATIONS == {station} and self._near(station,s,xy,.003)
                and yaw_ok and abs(s["tray_tilt"])<=math.radians(3)
                and abs(s["tray_speed"])<=.008 and abs(s["tray_spin"])<=.06
                and all(abs(s[k])<=.008 for k in ("dish_speed","lid_speed") if k in s)
                and s["dish_seated"] and s["lid_seated"] and s.get("assembly_support_contact",True))

    def _door_contact_motion(self,angle,handle_grip,opening):
        directed=angle if opening else -angle
        if handle_grip and self.previous_handle_angle is not None:
            self.gripped_travel=max(0.0,self.gripped_travel+directed-self.previous_handle_angle)
        self.previous_handle_angle=directed if handle_grip else None

    def _door_event(self,opening,s,contacts,operating,release_ok,t):
        angle=s["door_deg"]
        gripped=HANDLE_CONTACTS<=contacts and not s["door_open_grip"]
        self._door_contact_motion(angle,gripped and operating,opening)
        moved=self.gripped_travel>=5.0
        target=90.0 if opening else 0.0
        settled=abs(angle-target)<=1.5 and abs(s["door_rate"])<=2.0
        released=(s["door_open_grip"] or s.get("door_clear",False)) and not contacts & HANDLE_CONTACTS
        return self._held_for(operating and release_ok and moved and settled and released,t)

    def update(self,s):
        t=float(s["t"])
        if not math.isfinite(t) or (self.last_t is not None and t < self.last_t):
            raise ValueError("physics time must be finite and monotonically increasing; reset with a new observer")
        if t==self.last_t or self.step==len(STEPS) or self.violation:
            return self.score
        dt=0.0 if self.last_t is None else t-self.last_t
        self.last_t=t
        if dt>self.max_sample_gap+1e-9:
            self.hold_from=self.wait_from=self.previous_handle_angle=None
            self.gripped_travel=0.0
            self.shelf_released=False
            self.withdraw_started=False
            if not self.ready: self.wait_elapsed=0.0
        c=set(s["contacts"])
        identity=(s["tray_id"],s["dish_id"],s["lid_id"])
        seated=s["dish_seated"] and s["lid_seated"]
        if self.identity is None:
            # Establish identity and drawer contents at the real initial pose.
            if (all(identity) and seated and self._docked("cabinet",s)
                and self._in_place("cabinet",s,c) and abs(s["door_deg"])<=1.5
                and not c & (self.grasp_contacts|HANDLE_CONTACTS)):
                self.identity=identity
            return self.score
        if s.get("base_door_contact",False):
            self.violation={"t_s":t,"reason":"mobile base contacted the incubator door"}
            return self.score
        if identity!=self.identity or not seated:
            self.violation={"t_s":t,"reason":"sample identity changed" if identity!=self.identity else "dish or lid left its seat"}
            return self.score
        # Positive floor/bench support outside the three designated landing
        # surfaces contradicts a direct transfer. Contacts under both jaws are
        # not treated as an intentional intermediate set-down.
        if s["carry_open"] and "other_support" in c:
            self.violation={"t_s":t,"reason":"loaded tray released on another support"}
            return self.score
        carrying=(self.grasp_contacts<=c and not s["carry_open"]
                  and not c & STATIONS and abs(s["tray_tilt"])<=math.radians(5))
        carrying_phase=self.step in (1,2,3,8,9)
        if carrying_phase and not c & STATIONS and not c & self.grasp_contacts:
            if self.free_grasp_lost_at is None: self.free_grasp_lost_at=t
            if t-self.free_grasp_lost_at>=.12:
                self.violation={"t_s":t,"reason":"both carry fingers lost contact away from a station"}
                return self.score
        else:
            self.free_grasp_lost_at=None
        released=s["carry_open"] and not c & self.grasp_contacts
        clear=s["carry_clear"] and s["tray_clear"]
        opened=abs(s["door_deg"]-90)<=1.5 and abs(s["door_rate"])<=2.
        closed=abs(s["door_deg"])<=1.5 and abs(s["door_rate"])<=2.
        step=self.step
        if step in (2,4,6,8) and 3.0<s["door_deg"]<87.0 and abs(s["door_rate"])>2.0:
            if not s["carry_clear"] or (step not in (4,6) and not s["tray_clear"]):
                self.violation={"t_s":t,"reason":"transport arm or carrier entered moving door sweep"}
                return self.score
        if step==0:
            ref=self.supports["cabinet"]
            if (self._docked("cabinet",s) and carrying and
                math.dist(s["tray_xyz"][:2],ref[:2])<=.13 and s["tray_xyz"][2]>ref[2]+.004):
                self._advance(t)
        elif step==1:
            if carrying and clear and closed and self._docked("door",s):
                self._advance(t)
        elif step in (2,6):
            safe=(carrying and clear) if step==2 else (not c & self.grasp_contacts and self._in_place("shelf",s,c))
            ok=self._docked("door",s) and safe
            if self._door_event(True,s,c,ok,True,t): self._advance(t)
        elif step==3:
            placed=opened and self._in_place("shelf",s,c) and released
            if not placed:
                self.shelf_released=False
            elif self._docked("shelf",s) and self._held_for(True,t):
                self.shelf_released=True
            if not placed or (not self.shelf_released and not self._docked("shelf",s)):
                self.hold_from=None
            if self.shelf_released and s["carry_clear"]: self._advance(t)
        elif step in (4,8):
            safe=(not c & self.grasp_contacts and s["carry_clear"] and self._in_place("shelf",s,c)) if step==4 else (carrying and clear and s["tray_out_of_chamber"])
            if self._door_event(False,s,c,self._docked("door",s) and safe,True,t):
                self._advance(t)
                if step==4: self.incubation_start=t
        elif step==5:
            if abs(s["door_deg"])>3.0:
                self.violation={"t_s":t,"reason":"door reopened before P01 was ready"}
                return self.score
            valid=(closed and self._docked("wait",s) and not c & (self.grasp_contacts|HANDLE_CONTACTS)
                   and self._in_place("shelf",s,c))
            if self.clock_after_closure:
                if not self._in_place("shelf",s,c) or not closed:
                    self.violation={"t_s":t,"reason":"incubation interrupted at the shelf"}
                    return self.score
                # Transit elapses at normal speed. Acceleration is enabled only
                # between consecutive samples parked at W with the door shut.
                if dt<=self.max_sample_gap:
                    fast=valid and self.wait_from is not None
                    self.wait_elapsed+=dt*(self.wait_rate if fast else 1.)
                self.wait_from=(t if self.wait_from is None else self.wait_from) if valid else None
            elif valid:
                if self.wait_from is None: self.wait_from=t
                self.wait_elapsed=(t-self.wait_from)*self.wait_rate
            else:
                self.wait_from=None; self.wait_elapsed=0.
            if valid and self.wait_elapsed+1e-9>=self.incubation_s:
                self.ready_at=t; self._advance(t)
        elif step==7:
            if (opened and self._docked("shelf",s) and self._near("shelf",s,.025,.025)
                and self.grasp_contacts<=c and not s["carry_open"]):
                self.withdraw_started=True
            if self.withdraw_started and (s["carry_open"] or not opened):
                self.withdraw_started=False
            if self.withdraw_started and opened and carrying and clear and s["tray_out_of_chamber"]:
                self._advance(t)
        elif step==9:
            ok=(closed and self._docked("observation",s) and self._in_place("observation",s,c)
                and released and s["carry_clear"])
            if self._held_for(ok,t): self._advance(t)
        return self.score

