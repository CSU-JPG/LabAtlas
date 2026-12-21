"""Independent checks for the sealed dummy-tube handling task."""

from collections import deque
import math

from simbench.workcell.native_session import HZ, OrderedChecks

CRITERIA = ("load_a", "load_b", "close_lid", "start_preset", "open_after_unlock",
            "return_a", "return_b", "close_final_lid")
TUBE_STILL_M_S = .003
UPRIGHT_DEG = 5
DWELL_S = .25
CLOSED_DEG = 2
OPEN_DEG = 85


class Checks:
    def __init__(self, targets):
        self.hz = HZ
        self.trackers = {name: OrderedChecks((name,), self.hz) for name in CRITERIA}
        self.targets = targets
        self._start_motion_tick = None
        self._start_motion_positions = {}
        self._start_interlock_previous = None
        self._start_interlock_changes = deque(maxlen=32)
        self._start_interlock_ticks = 0
        self._start_interlock_ready_ticks = 0
        self._start_interlock_change_count = 0

    def placement(self, tubes, sample, location, *, tick=None):
        tube = tubes[sample]
        position = tube["position_m"]
        speed_m_s = tube["speed_m_s"]
        start_motion = location == "well" and tick is not None
        if start_motion:
            speed_m_s = self._start_displacement_speed(sample, position, tick)
        target = self.targets[location][sample]
        radial = math.hypot(position[0] - target[0], position[1] - target[1])
        height = abs(position[2] - target[2])
        valid = (radial <= (.00065 if location == "well" else .001)
                 and height <= .001 and tube["tilt_deg"] <= UPRIGHT_DEG
                 and speed_m_s is not None and speed_m_s < TUBE_STILL_M_S
                 and tube["sealed"] and not tube["held"])
        evidence = {"radial_error_mm": radial * 1000, "height_error_mm": height * 1000,
                    "tilt_deg": tube["tilt_deg"], "speed_mm_s": tube["speed_m_s"] * 1000,
                    "held": tube["held"], "sealed": tube["sealed"]}
        if start_motion:
            evidence["displacement_speed_mm_s"] = (
                None if speed_m_s is None or not math.isfinite(speed_m_s) else speed_m_s * 1000
            )
        return valid, evidence

    def _start_displacement_speed(self, sample, position, tick):
        previous = self._start_motion_positions.get(sample)
        if previous is None or self._start_motion_tick is None:
            return None
        next_tick = self._start_motion_tick + 1
        # Workcell checks interlocks before observe() for the immediate next physics tick.
        if tick is not None and tick != next_tick:
            return None
        return math.dist(previous, position) * self.hz

    def observe(self, tick, lid_deg, tubes, status, started):
        closed, opened = abs(lid_deg) <= CLOSED_DEG, abs(lid_deg) >= OPEN_DEG
        for key, tracker in self.trackers.items():
            if tracker.current is not None:
                self._observe_check(key, tracker, tick, lid_deg, closed, opened, tubes, status, started)
        self._start_motion_tick = tick
        self._start_motion_positions = {
            sample: tuple(data["position_m"]) for sample, data in tubes.items()
        }

    def _observe_check(self, key, tracker, tick, lid_deg, closed, opened, tubes, status, started):
        states = {"lid_deg": lid_deg, "device_status": status}
        duration = DWELL_S
        if key in ("load_a", "load_b", "return_a", "return_b"):
            loading = key.startswith("load")
            sample = key[-1].upper()
            location = "well" if loading else "recovery"
            placed, evidence = self.placement(tubes, sample, location)
            states.update(sample=sample, **evidence)
            phase = "ready" if loading else "complete"
            valid = placed and opened and status == phase
        elif key in ("close_lid", "close_final_lid"):
            location = "well" if key == "close_lid" else "recovery"
            evaluated = {s: self.placement(tubes, s, location) for s in ("A", "B")}
            states["placements"] = {s: data for s, (_, data) in evaluated.items()}
            placements_ready = all(ok for ok, _ in evaluated.values())
            phase = "ready" if key == "close_lid" else "complete"
            valid = closed and placements_ready and status == phase
        elif key == "start_preset":
            evaluated = {s: self.placement(tubes, s, "well", tick=tick) for s in tubes}
            placements_ready = all(ok for ok, _ in evaluated.values())
            valid = started and closed and placements_ready
            states["physical_start_contact"] = started
            states["placements"] = {s: data for s, (_, data) in evaluated.items()}
            duration = 0
        else:
            valid = status == "complete" and opened
        if key in ("close_lid", "start_preset"):
            self._record_start_interlock(tick, key, closed, placements_ready)
        tracker.update(valid, duration, tick, **states)

    def _record_start_interlock(self, tick, criterion, lid_closed, placements_ready):
        self._start_interlock_ticks += 1
        if lid_closed and placements_ready:
            self._start_interlock_ready_ticks += 1
        state = (criterion, lid_closed, placements_ready)
        if state == self._start_interlock_previous:
            return
        self._start_interlock_previous = state
        self._start_interlock_change_count += 1
        self._start_interlock_changes.append({
            "sim_time_s": tick / self.hz,
            "criterion": criterion,
            "lid_closed": lid_closed,
            "placements_ready": placements_ready,
        })

    def result(self):
        checks = {name: tracker.result()["scoring_checks"][name] for name, tracker in self.trackers.items()}
        report = {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
        evidence = report["scoring_checks"]["start_preset"]["evidence"]
        if evidence["status"] == "failed":
            evidence["start_interlocks"] = {
                "observed_ticks": self._start_interlock_ticks,
                "ready_ticks": self._start_interlock_ready_ticks,
                "change_count": self._start_interlock_change_count,
                "recent_changes": list(self._start_interlock_changes),
            }
        return report
