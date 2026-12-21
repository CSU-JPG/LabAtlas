"""Score independently observed progress in the controlled pendulum experiment."""

from collections import defaultdict
import math

import numpy as np

from model.judge import ContactReadback, PATH


IDS = ("mount_same_marker", "mount_short_marker", "settle_pendulums", "grasp_driver",
       "draw_driver", "release_driver", "clear_swing", "compare_amplitudes")
TAGS = ("SameTag", "ShortTag")
DRIVER = PATH + "/Driver"


class Checks:
    def __init__(self, robot, apparatus, markers, cfg, hz, start_tolerance_deg):
        self.hz = hz
        self.robot, self.p, self.markers = robot, apparatus, markers
        self.rule = cfg["protocol"]
        self.contact = ContactReadback(1 / hz, "/World/Laboratory/" + cfg["environment"]["surface_prim"])
        driver = apparatus.spec["driver"]
        target = driver["initial_angle_deg"]
        self.start_travel = apparatus.lengths[apparatus.driver] * np.sin(
            np.radians([target - start_tolerance_deg, target + start_tolerance_deg]))
        self.driver_rest_y = apparatus.centers[apparatus.driver, 1]
        self.start_y = self.driver_rest_y - self.start_travel[::-1]
        self.weight_half_size = np.array([driver["half_width_m"], driver["half_depth_m"], driver["height_m"] / 2])
        self.window = round(3.0 * hz), round(self.rule["observe_s"] * hz)
        self.completed = {}
        self.latest = {}
        self.mount_ticks = {tag: 0 for tag in TAGS}
        self.rest_z = None
        self.settle_ticks = 0
        self.grasp_ticks = 0
        self.was_driver_held = False
        self.release_candidate = None
        self.release_ticks = 0
        self.release = None
        self.active_release_tick = None
        self.samples = 0
        self.extrema = None

    def record(self, key, passed, tick, *, replace=False, **measurements):
        observed = dict(sim_time_s=tick / self.hz, **measurements)
        self.latest[key] = observed
        if passed and (replace or key not in self.completed):
            self.completed[key] = dict(status="passed", **observed)

    def rack_contacts(self):
        finger_loads = defaultdict(float)
        other_load = 0.
        for paths, force in self.contact.contacts.items():
            for actor in paths[:2]:
                if not actor.startswith("/World/Marvin/"):
                    continue
                if DRIVER in paths[:2]:
                    if actor.startswith(("/World/Marvin/Hand/", "/World/Marvin/LeftHand/")):
                        finger_loads[actor] += force
                elif any(path.startswith(PATH + "/") for path in paths):
                    other_load += force
        strongest = sorted(finger_loads.values(), reverse=True)
        return float(strongest[1]) if len(strongest) > 1 else 0., float(other_load)

    def hand_clearance(self, side, centers, rotation):
        pads = np.vstack([self.robot.pads(arm) for arm in ("left", "right")])
        local = rotation[side].inv().apply(pads - centers[side])
        outside = np.maximum(np.abs(local) - self.weight_half_size, 0.)
        return float(np.min(np.linalg.norm(outside, axis=1)))

    def result(self):
        checks = {}
        for key in IDS:
            passed = key in self.completed
            evidence = self.completed.get(key, dict(status="failed", **self.latest.get(key, {})))
            checks[key] = {"passed": passed, "evidence": evidence}
        return {
            "scoring_policy": "independent_progress",
            "success": all(entry["passed"] for entry in checks.values()),
            "scoring_checks": checks,
        }

    def observe(self, tick):
        self.p.read()
        p = self.p
        marker_states = {}
        for tag, key in zip(TAGS, IDS[:2], strict=True):
            marker = self.markers.measure(tag, self.contact)
            self.mount_ticks[tag] = self.mount_ticks[tag] + 1 if marker["mounted"] else 0
            marker_states[tag] = marker
            self.record(key, self.mount_ticks[tag] >= math.ceil(.13 * self.hz), tick,
                        stable_s=self.mount_ticks[tag] / self.hz, **marker)

        side = p.driver
        speed = float(np.linalg.norm(p.velocity[side, :3]))
        driver_y = p.centers[side, 1]
        travel = float(self.driver_rest_y - driver_y)
        within_start = bool(self.start_y[0] <= driver_y <= self.start_y[1])
        slow = speed <= self.rule["maximum_release_speed_m_s"]
        threshold = self.rule["contact_threshold_n"]
        grip, other_load = self.rack_contacts()
        load = float(self.contact.object_load("Driver"))
        evidence = dict(driver_speed_m_s=speed, starting_side_travel_m=travel,
                        grasp_force_n=grip, driver_contact_n=load, other_rack_contact_n=other_load)

        markers_ready = all(marker_states[tag]["mounted"] for tag in TAGS)
        if markers_ready:
            if self.rest_z is None:
                self.rest_z = p.centers[:, 2].copy()
            vertical = float(np.max(np.abs(p.centers[:, 2] - self.rest_z)))
            fastest = float(np.max(np.linalg.norm(p.velocity[:, :2], axis=1)))
            angle = float(np.max(np.abs(p.angles)))
            settled = (max(load, other_load) < threshold and fastest < .003 and angle < .006
                       and vertical < self.rule["rest_vertical_tolerance_m"])
        else:
            vertical = None
            fastest = float(np.max(np.linalg.norm(p.velocity[:, :2], axis=1)))
            angle = float(np.max(np.abs(p.angles)))
            settled = False
        self.settle_ticks = self.settle_ticks + 1 if settled else 0
        if not settled:
            self.rest_z = None
        self.record(IDS[2], self.settle_ticks >= math.ceil(self.rule["settle_s"] * self.hz), tick,
                    stable_s=self.settle_ticks / self.hz, markers_in_place=markers_ready,
                    vertical_range_m=vertical, maximum_horizontal_speed_m_s=fastest,
                    maximum_angle_rad=angle, driver_contact_n=load, other_rack_contact_n=other_load)

        grasping = grip >= threshold
        self.grasp_ticks = self.grasp_ticks + 1 if grasping else 0
        self.record(IDS[3], self.grasp_ticks >= math.ceil(.05 * self.hz), tick,
                    stable_s=self.grasp_ticks / self.hz, **evidence)
        drawing = grasping and within_start and slow
        self.record(IDS[4], drawing, tick, within_start_range=within_start,
                    within_speed_limit=slow, **evidence)

        release_started = self.release_candidate is None and self.was_driver_held and load < threshold
        if release_started:
            if within_start and slow and other_load < threshold:
                self.release_candidate = (tick, speed, travel)
                self.release_ticks = 1
        elif self.release_candidate is not None:
            if load < threshold and other_load < threshold:
                self.release_ticks += 1
            else:
                self.release_candidate = None
                self.release_ticks = 0

        release_valid = self.release_candidate is not None and self.release_ticks >= math.ceil(.06 * self.hz)
        release_measurements = dict(
            within_start_range=within_start, within_speed_limit=slow,
            release_stable_s=self.release_ticks / self.hz, **evidence,
        )
        if release_valid:
            released_at, release_speed, release_travel = self.release_candidate
            self.release = (released_at, release_speed, release_travel)
            if IDS[7] not in self.completed:
                self.active_release_tick = released_at
                self.samples = 0
                self.extrema = None
            release_measurements.update(
                release_at_s=released_at / self.hz,
                release_speed_m_s=release_speed,
                release_travel_m=release_travel,
            )
            self.record(IDS[5], True, tick, replace=IDS[7] not in self.completed,
                        **release_measurements)
            self.release_candidate = None
            self.release_ticks = 0
        else:
            self.record(IDS[5], False, tick, **release_measurements)
        self.was_driver_held = load >= threshold

        if self.active_release_tick is None or IDS[7] in self.completed:
            return
        elapsed = tick - self.active_release_tick
        first, last = self.window
        clearance = self.hand_clearance(side, p.centers, p.rotation)
        clear = clearance >= self.rule["minimum_path_clearance_m"]
        no_contact = max(load, other_load) < threshold
        if elapsed <= first:
            self.record(IDS[6], clear and no_contact, tick, observed_s=elapsed / self.hz,
                        hand_clearance_m=clearance, driver_contact_n=load,
                        other_rack_contact_n=other_load)
        if not no_contact:
            self.active_release_tick = None
            self.samples = 0
            self.extrema = None
            return
        if elapsed < first:
            return

        window_evidence = dict(
            release_at_s=self.active_release_tick / self.hz,
            observed_s=elapsed / self.hz,
            hand_clearance_m=clearance,
            observation_samples=self.samples,
            markers_in_place=markers_ready,
        )
        expected_elapsed = first + self.samples
        if elapsed != expected_elapsed or not clear or elapsed > last:
            self.record(IDS[7], False, tick, **window_evidence)
            self.active_release_tick = None
            self.samples = 0
            self.extrema = None
            return

        values = np.array([p.centers[:, 1], p.angles])
        self.extrema = ((values.copy(), values.copy()) if self.extrema is None else
                        (np.minimum(self.extrema[0], values), np.maximum(self.extrema[1], values)))
        self.samples += 1
        window_evidence["observation_samples"] = self.samples
        if elapsed == last:
            same, short = (p.names.index(name) for name in ("Same", "Short"))
            swing, angle = (self.extrema[1] - self.extrema[0]) / 2
            same_mm, short_mm = float(swing[same] * 1000), float(swing[short] * 1000)
            valid = markers_ready and min(same_mm, short_mm) > 1.
            window_evidence.update(
                same_amplitude_mm=same_mm, short_amplitude_mm=short_mm,
                same_amplitude_deg=float(np.degrees(angle[same])),
                short_amplitude_deg=float(np.degrees(angle[short])),
                markers_in_place=markers_ready,
            )
            self.record(IDS[7], valid, tick, **window_evidence)
            if not valid:
                self.active_release_tick = None
                self.samples = 0
                self.extrema = None
