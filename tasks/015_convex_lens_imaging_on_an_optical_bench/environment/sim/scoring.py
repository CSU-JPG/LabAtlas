"""Score source illumination, both lens settings and both images."""

import math
from pathlib import Path

from simbench.workcell.native_session import OrderedChecks
from simbench.config.task_config import load_task_config

STEPS = ("light_source", "set_first_distance", "focus_first_image",
         "set_second_distance", "focus_second_image", "observe_final_image")


class Checks:
    def __init__(self):
        self.trackers = {name: OrderedChecks((name,)) for name in STEPS}
        task = load_task_config(Path(__file__).resolve().parents[2])
        self.distance_errors_m = {distance: task.relative_tolerance_for(distance)
                                  for distance in (.150, .200)}

    def observe(self, step, lit, geometry, speed, clearance):
        u, v, focus, blur, _ = geometry
        lens_speed, screen_speed = map(float, speed)
        still = max(abs(lens_speed), abs(screen_speed)) < .002
        sharp = v > 0 and focus - .004 <= v <= focus + .004 and blur < .0012
        evidence = dict(
            illuminated=lit, object_distance_mm=u * 1000, image_distance_mm=v * 1000,
            focal_plane_mm=focus * 1000 if math.isfinite(focus) else None,
            blur_mm=blur * 1000, lens_speed_mm_s=lens_speed * 1000,
            screen_speed_mm_s=screen_speed * 1000,
            hand_rail_clearance_mm=None if clearance is None else clearance * 1000,
        )
        for name, tracker in self.trackers.items():
            if tracker.current is None:
                continue
            valid = lit
            if name != "light_source":
                distance = .150 if name in STEPS[1:3] else .200
                valid = valid and still and abs(u - distance) <= self.distance_errors_m[distance] + 1e-12
            if name in ("focus_first_image", "focus_second_image", "observe_final_image"):
                valid = valid and sharp
            if name == "observe_final_image":
                valid = valid and clearance is not None and clearance >= .100
            tracker.update(valid, 2.0 if name == "observe_final_image" else .18, step, **evidence)

    def result(self):
        checks = {name: tracker.result()["scoring_checks"][name] for name, tracker in self.trackers.items()}
        return {"success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
