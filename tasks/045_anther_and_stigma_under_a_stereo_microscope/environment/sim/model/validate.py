"""Score each specimen from independently measured stage and optical conditions."""
import numpy as np
from scipy.spatial.transform import Rotation

SCOPE = "/World/Instruments/Microscope"
PANS = tuple(f"/World/Instruments/{name}/Body" for name in ("AntherPan", "StigmaPan"))
ARMS = ("/World/Robot/Left", "/World/Robot/Left/Right")
FINGERS = tuple(tuple(path + "/panda_" + side + "finger" for side in ("left", "right")) for path in ARMS)
KNOB = SCOPE + "/FocusKnobs"
STAGE = SCOPE + "/Body"
TABLE = "/World/WorktopCollider"
STEPS = ("place_anther", "focus_anther", "observe_anther", "swap_specimens", "focus_stigma", "observe_stigma")


def rotate(pose, point):
    return pose[:3] + Rotation.from_quat(pose[3:]).apply(point)


class Validator:
    def __init__(self, snapshot):
        self.hz = snapshot["physics_hz"]
        self.config = snapshot["configuration"]
        self.options = self.config["execution"]
        self.field = np.array(snapshot["field_m"])
        self.focus_point = snapshot["focus_point_head_m"]
        self.specimen_centers = snapshot["specimen_centers_pan_m"]
        self.last_support = [None, None]
        self.lifted = np.zeros((2, 2), dtype=bool)
        self.grip_frames = np.zeros((2, 2), dtype=int)
        self.recent_grip = np.full((2, 2, 2), -10000)
        self.anther_was_on_stage = False
        observe_frames = round(self.options["observation_s"] * self.hz)
        self.required = (5, 5, observe_frames, 5, 5, observe_frames)
        self.consecutive = [0] * len(STEPS)
        self.longest = self.consecutive.copy()
        self.completed = {}
        self.observed = {}
        self.best_centered_focus = [None, None]

    def feed(self, step, row):
        pose, velocity = row["pose"], row["v"]
        focus_point = rotate(pose[2], self.focus_point)
        center = np.array([rotate(pose[i], point) for i, point in enumerate(self.specimen_centers)])
        if step == 0:
            self.initial = pose.copy()
            self.optical_initial = np.asarray(row["optics"])
            self.shaft_ref = Rotation.from_quat(pose[3, 3:])
        optics = row["optics"]
        optics_ok = bool(np.allclose(optics, self.optical_initial, rtol=1e-6, atol=1e-6)
                         and optics[0] == 8 and optics[1] and min(optics[2:7]) > 0.
                         and np.allclose(optics[2:7], self.config["scope"]["incident_led_intensity"]))
        angle = (Rotation.from_quat(pose[3, 3:]) * self.shaft_ref.inv()).as_rotvec()[0]
        rack = float(pose[2, 2] - self.initial[2, 2])
        tilt = Rotation.from_quat(pose[:2, 3:]).apply([0, 0, 1])[:, 2]
        pairs = {frozenset((a, b)): float(impulse) for a, b, _, _, impulse in row["contacts"]}

        def contact(a, b):
            return pairs.get(frozenset((a, b)), 0.)

        for i, pan in enumerate(PANS):
            for support in (TABLE, STAGE):
                if contact(pan, support) * self.hz >= .025:
                    self.last_support[i] = support
            if pose[i, 2] > self.field[2] + .005 or pose[i, 2] < self.initial[i, 2] - .003:
                self.last_support[i] = None
            for side, fingers in enumerate(FINGERS):
                for j, finger in enumerate(fingers):
                    if contact(pan, finger) > .00016:
                        self.recent_grip[i, side, j] = step
                if np.all(self.recent_grip[i, side] >= step - 3):
                    self.grip_frames[i, side] += 1
                    if pose[i, 2] > self.field[2] + .006:
                        self.lifted[i, side] = True

        center_error = np.linalg.norm((center - focus_point)[:, :2], axis=1)
        stage_error = abs(pose[:2, 2] - self.field[2])
        focus_error = abs(center[:, 2] - focus_point[2])
        stage_supported = np.array([self.last_support[i] == STAGE and stage_error[i] <= .0015
                                    and tilt[i] > .995 for i in range(2)])
        placed = stage_supported & (center_error <= .012)
        self.anther_was_on_stage |= bool(placed[0])
        anther_returned = (self.anther_was_on_stage and self.last_support[0] == TABLE
                           and np.linalg.norm(pose[0, :3] - self.initial[0, :3]) < .008 and tilt[0] > .995)
        rack_correct = abs(rack + angle / self.config["scope"]["pinion_ratio_rad_per_m"]) < .0010
        tips = np.array([rotate(finger, (0., 0., .051)) for finger in pose[7:11]])
        clearance = float(np.linalg.norm(tips[:, :2] - self.field[:2], axis=1).min())
        hands_clear = clearance > .062 and not any(
            contact(body, finger) > .00006
            for body in (*PANS, KNOB) for fingers in FINGERS for finger in fingers
        )
        resting = ((np.linalg.norm(velocity[:2, :3], axis=1) < .0015)
                   & (np.linalg.norm(velocity[:2, 3:], axis=1) < .035)
                   & (abs(velocity[2, 2]) < .001))
        centered = stage_supported & (center_error <= self.options.get("field_center_tolerance_m", .0027))
        visible = centered & (focus_error <= self.options["focus_tolerance_m"])
        focusing = visible & resting & rack_correct
        observing = visible & resting & hands_clear & optics_ok
        conditions = (placed[0] and self.lifted[0].any(), focusing[0], observing[0],
                      anther_returned and placed[1] and self.lifted[1].any(), focusing[1], observing[1])
        common = {"step": step, "time_s": step / self.hz, "pans_m": pose[:2, :3].tolist(),
                  "shaft_angle_rad": float(angle), "rack_motion_m": rack,
                  "clearance_from_field_m": clearance, "support_paths": self.last_support.copy(),
                  "opposed_grip_steps": self.grip_frames.tolist(), "anther_returned": bool(anther_returned),
                  "illumination_and_magnification_held": optics_ok}
        readings = []
        for i in range(2):
            best = self.best_centered_focus[i]
            if centered[i] and (best is None or focus_error[i] < best):
                self.best_centered_focus[i] = float(focus_error[i])
            readings.append({**common, "field_error_m": float(center_error[i]),
                             "focus_error_m": float(focus_error[i]),
                             "stage_support_error_m": float(stage_error[i]),
                             "closest_focus_error_m_while_centered": self.best_centered_focus[i]})
        for i, (name, valid, required) in enumerate(zip(STEPS, conditions, self.required)):
            self.consecutive[i] = self.consecutive[i] + 1 if valid else 0
            self.longest[i] = max(self.longest[i], self.consecutive[i])
            evidence = dict(readings[i // 3], longest_valid_s=self.longest[i] / self.hz)
            self.observed[name] = evidence
            if self.consecutive[i] >= required:
                self.completed.setdefault(name, evidence)

    def result(self):
        checks = {}
        for name in STEPS:
            passed = name in self.completed
            evidence = self.completed.get(name, self.observed[name])
            checks[name] = {"passed": passed,
                            "evidence": {"status": "passed" if passed else "failed", **evidence}}
        return {"scoring_policy": "independent_progress",
                "success": all(check["passed"] for check in checks.values()), "scoring_checks": checks}
