"""Score the hydraulic setup, press, hold and release from their measured states."""
from collections import deque
import math


STEPS = ('load_centered_and_released', 'both_zero_markers_aligned', 'hands_clear_and_both_pistons_within_travel', 'central_press_at_first_line', 'continuous_hold', 'pressure_released_and_load_settled')


class Judge:
    def __init__(self, spec, area):
        self.s = spec
        self.area = area
        self.events = {}
        self.mark_touched = set()
        self.load_contact_seen = False
        self.load_moved_by_contact = False
        self.placement_settle = 0.
        self.baseline = None
        self.pressed_lowest_z = None
        self.hold = 0.
        self.settle = 0.
        self.latest = {}
        self.recent = None
        self.max_continuous_hold = 0.

    def mark(self, index, t, **data):
        name = STEPS[index]
        if name not in self.events:
            self.events[name] = {"event": name, "time_s": round(t, 4), **data}
            print(f"Milestone {name} at {t:.3f} s", flush=True)

    def sample(self, t, dt, state, contacts):
        spec = self.s
        min_force = spec["contact_minimum_n"]
        x, y, _ = state["Weight"]
        sx, sy = spec["load_start_xy_m"]
        tray_x, tray_y = spec["large"]["x_m"], spec["cylinder_y_m"]
        center_error = math.hypot(x-tray_x, y-tray_y)
        held_weight = contacts.get("Robot:Weight", 0) >= min_force
        markers = ("LargeMarker", "SmallMarker")
        touched = {marker for marker in markers if contacts.get(f"Robot:{marker}", 0) >= min_force}
        marker_errors = {marker: state[marker][2] - state[marker.replace("Marker", "Piston")][2]
                         for marker in markers}
        piston_z = {side: float(state[side.title()+"Piston"][2]) for side in ("small", "large")}
        if self.recent is None:
            self.recent = deque(maxlen=max(2, math.ceil(spec["reading_window_s"] / dt) + 1))
        self.recent.append((piston_z["small"], piston_z["large"], contacts.get("LargePiston:Weight", 0)))
        enough = len(self.recent) == self.recent.maxlen
        plate_top = piston_z["large"] + spec["large"]["platform_top_m"] - spec["large"]["face_m"]
        contact_average = sum(row[2] for row in self.recent) / len(self.recent)
        tray_contact = bool(enough and contact_average >= spec["minimum_tray_support_n"]
                            and abs(float(state["Weight"][2]) - plate_top) <= spec["tray_seat_tolerance_m"])
        spans = [max(row[i] for row in self.recent) - min(row[i] for row in self.recent) for i in (0, 1)]
        drift = [abs(self.recent[-1][i] - self.recent[0][i]) for i in (0, 1)]
        interior = all(spec[side]["stroke_m"][0] + 0.003 < piston_z[side] - spec[side]["face_m"]
                       < spec[side]["stroke_m"][1] - 0.003 for side in piston_z)
        clear = all(state[f"{side}Index"][1] <= spec["marker_y_m"] - spec["hand_clearance_m"]
                    for side in ("Right", "Left"))
        settled = (enough and max(spans) <= spec["maximum_reading_span_m"]
                   and max(drift) <= spec["settled_velocity_m_s"] * (len(self.recent) - 1) * dt)
        line = spec["small"]["face_m"] - spec["first_line_drop_m"]
        line_error = piston_z["small"] - line
        center_press = state["contact_center_m"] is not None and state["contact_center_m"] <= 0.016
        pushing = contacts.get("Robot:SmallPiston", 0) >= min_force
        pressing = pushing and center_press
        at_line = abs(line_error) <= spec["first_line_tolerance_m"]

        self.latest = {
            "time_s": t,
            "tray_center_error_mm": 1000 * center_error,
            "marker_errors_mm": {k: 1000*v for k, v in marker_errors.items()},
            "first_line_error_mm": 1000 * line_error, "hand_clear": clear,
            "piston_settled": settled, "center_press": center_press,
            "recent_reading_span_mm": [1000*x for x in spans],
            "piston_heights_m": piston_z, "weight_xyz_m": state["Weight"].tolist(),
        }

        self.load_contact_seen |= held_weight
        self.load_moved_by_contact |= self.load_contact_seen and math.hypot(x - sx, y - sy) > .019
        at_center = center_error <= spec["place_center_tolerance_m"]
        resting = tray_contact and not held_weight and at_center and state["weight_speed_m_s"] < .004
        self.placement_settle = self.placement_settle + dt if resting else 0.
        if self.load_moved_by_contact and self.placement_settle + 1e-9 >= .20:
            self.mark(0, t, center_error_mm=center_error * 1000.)

        self.mark_touched.update(touched)
        aligned = max(map(abs, marker_errors.values())) <= spec["marker_tolerance_m"]
        if self.mark_touched == set(markers) and aligned:
            self.mark(1, t, alignment_mm={name: error * 1000. for name, error in marker_errors.items()})
        if not touched and not pushing and clear and interior and tray_contact and settled and not at_line:
            self.baseline = piston_z
            self.mark(2, t, initial_piston_positions_m=piston_z)

        if pushing and tray_contact:
            if self.pressed_lowest_z is None or piston_z["small"] < self.pressed_lowest_z:
                self.pressed_lowest_z = piston_z["small"]
        if pressing and at_line and tray_contact:
            self.mark(3, t, center_contact_error_mm=state["contact_center_m"] * 1000.,
                      first_line_error_mm=line_error * 1000.)
        markers_at_baseline = self.baseline is not None and all(
            abs(state[side.title()+"Marker"][2] - self.baseline[side]) <= spec["marker_tolerance_m"]
            for side in piston_z)
        valid_hold = pressing and at_line and tray_contact and settled and markers_at_baseline
        self.hold = self.hold + dt if valid_hold else 0.
        self.max_continuous_hold = max(self.max_continuous_hold, self.hold)
        if self.hold + 1e-9 >= spec["hold_s"] and STEPS[4] not in self.events:
            small_down = self.baseline["small"] - piston_z["small"]
            large_up = piston_z["large"] - self.baseline["large"]
            self.mark(4, t, hold_s=self.hold, small_down_mm=small_down * 1000., large_up_mm=large_up * 1000.,
                      small_swept_ml=small_down * self.area["small"] * 1e6,
                      large_swept_ml=large_up * self.area["large"] * 1e6, held_face_heights_m=piston_z)

        returned = (self.pressed_lowest_z is not None and piston_z["small"] >= self.pressed_lowest_z + .012)
        valid_release = not pushing and not held_weight and clear and returned and tray_contact and settled and at_center
        self.settle = self.settle + dt if valid_release else 0.
        if self.settle + 1e-9 >= spec["settle_s"]:
            self.mark(5, t, settle_s=self.settle, lowest_pressed_height_m=self.pressed_lowest_z,
                      released_height_m=piston_z["small"])
        self.latest.update(markers_touched=sorted(self.mark_touched), valid_baseline_sample=self.baseline is not None,
                           markers_at_baseline=markers_at_baseline, maximum_continuous_hold_s=self.max_continuous_hold,
                           lowest_pressed_height_m=self.pressed_lowest_z)

    def result(self):
        checks = {}
        for step in STEPS:
            passed = step in self.events
            evidence = self.events.get(step, self.latest)
            checks[step] = {"passed": passed, "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(row["passed"] for row in checks.values()), "scoring_checks": checks}
