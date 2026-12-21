"""Accumulate independent spring-load readings from trusted physics."""

STEP_IDS = ("observe_50g", "observe_100g", "observe_150g", "return_masses")
LOAD_STEPS = STEP_IDS[:3]


class Progress:
    def __init__(self, wait_s, stable_s):
        self.wait_s, self.stable_s = wait_s, stable_s
        self.completed = {}
        self.trackers = {
            name: {"since": None, "stable_since": None, "last": {}}
            for name in STEP_IDS
        }

    def sample(self, name, t, *, eligible, stable, matches, evidence):
        if name in self.completed:
            return
        tracker = self.trackers[name]
        tracker["last"] = {
            **evidence,
            "eligible": bool(eligible),
            "stable": bool(stable),
            "matches_measurement": bool(matches),
        }
        if not eligible:
            tracker["since"] = tracker["stable_since"] = None
            return
        if tracker["since"] is None:
            tracker["since"] = t
        if stable and matches:
            if tracker["stable_since"] is None:
                tracker["stable_since"] = t
        else:
            tracker["stable_since"] = None
        wait = self.wait_s if name in LOAD_STEPS else self.stable_s
        duration = t - tracker["since"]
        if (duration + 1e-9 >= wait and tracker["stable_since"] is not None
                and t - tracker["stable_since"] + 1e-9 >= self.stable_s):
            self.completed[name] = {"time_s": t, "continuous_s": duration, **evidence}
            tracker["since"] = tracker["stable_since"] = None
            tracker["last"] = {}

    def result(self):
        checks = {}
        for name in STEP_IDS:
            if name in self.completed:
                evidence = {"status": "passed", **self.completed[name]}
            elif self.trackers[name]["last"]:
                evidence = {"status": "failed", **self.trackers[name]["last"]}
            else:
                evidence = {"status": "blocked"}
            checks[name] = {"passed": name in self.completed, "evidence": evidence}
        return {"success": len(self.completed) == len(STEP_IDS), "scoring_checks": checks}


class PhysicalChecks:
    def __init__(self, data, dt, tolerance):
        self.data = data
        self.dt = dt
        self.rules = data.rules
        self.tolerance = tolerance
        self.progress = Progress(
            self.rules["observation_wait_s"], self.rules["stable_duration_s"]
        )
        self.loaded_by_step = {}
        self.load_observations = {}
        self.touch = {}
        self.observe()

    def _contacts(self, t):
        data = self.data
        for row in data.e.contacts:
            pair = frozenset((row["actor0"], row["actor1"]))
            if data.tray_path in pair or any(path in pair for path in data.mass_paths):
                self.touch[pair] = row["time_s"]
        data.e.contacts.clear()
        self.touch = {
            pair: when for pair, when in self.touch.items() if t - when <= 0.10
        }

    def observe(self):
        import numpy as np

        data = self.data
        if len(self.progress.completed) == len(STEP_IDS):
            data.e.contacts.clear()
            return
        t = data.e.steps * self.dt
        self._contacts(t)
        states = data.body_states()
        tray = states[data.tray_path]
        masses = [states[path] for path in data.mass_paths]
        hand_contact = {
            path for pair in self.touch
            if any(item.startswith("/World/DualArm/") for item in pair)
            for path in pair
        }
        extension = float(data.baseline_z - tray[0][2])
        speed_limit = self.rules["stable_vertical_speed_m_s"]
        tray_stable = abs(tray[2][2]) <= speed_limit
        stack = []
        support = data.tray_path
        for i in sorted(range(len(masses)), key=lambda j: masses[j][0][2]):
            path, mass = data.mass_paths[i], masses[i]
            offset = mass[0] - tray[0]
            if (
                np.linalg.norm(offset[:2]) <= self.rules["placement_center_tolerance_m"]
                and abs(offset[2] - len(stack) * data.height) <= 0.0025
                and frozenset((support, path)) in self.touch
            ):
                stack.append(i)
                support = path
        for count in range(1, len(data.mass_paths) + 1):
            if len(stack) == count and count not in self.load_observations:
                self.load_observations[count] = {
                    "time_s": t,
                    "mass_ids": list(stack),
                    "added_mass_g": round(
                        sum(data.mass_kg[i] for i in stack) * 1000, 3
                    ),
                }

        for count, name in enumerate(LOAD_STEPS, 1):
            if name in self.progress.completed:
                continue
            required = set().union(*(
                self.loaded_by_step.get(previous, set())
                for previous in LOAD_STEPS[:count - 1]
            ))
            expected = sum(data.mass_kg[i] for i in stack) * data.g / data.k
            hands_touch_load = bool(
                hand_contact & {data.tray_path, *(data.mass_paths[i] for i in stack)}
            )
            eligible = (
                len(stack) == count and required.issubset(stack) and not hands_touch_load
            )
            evidence = {
                "extension_m": extension,
                "tray_vertical_speed_m_s": float(tray[2][2]),
                "mass_ids": list(stack),
                "added_mass_g": round(
                    sum(data.mass_kg[i] for i in stack) * 1000, 3
                ),
                "expected_extension_m": expected,
                "hands_touch_load": hands_touch_load,
            }
            self.progress.sample(
                name, t, eligible=eligible, stable=tray_stable,
                matches=abs(extension - expected) <= self.tolerance * expected,
                evidence=evidence,
            )
            if name in self.progress.completed and name not in self.loaded_by_step:
                self.loaded_by_step[name] = set(stack)

        if not self.load_observations or "return_masses" in self.progress.completed:
            return

        pockets = {}
        stable = tray_stable
        for i, mass in enumerate(masses):
            slot = int(np.argmin(
                np.linalg.norm(data.slot_positions[:, :2] - mass[0][:2], axis=1)
            ))
            offset = mass[0] - data.slot_positions[slot]
            upright = 1 - 2 * (mass[1][1] ** 2 + mass[1][2] ** 2) >= 0.995
            if (
                np.linalg.norm(offset[:2]) <= self.rules["return_center_tolerance_m"]
                and abs(offset[2]) <= 0.0025 and upright
                and data.mass_paths[i] not in hand_contact
            ):
                pockets[i] = slot
            stable = (
                stable and np.linalg.norm(mass[2]) <= speed_limit
                and np.linalg.norm(mass[3]) <= 0.05
            )
        evidence = {
            "extension_m": extension,
            "tray_vertical_speed_m_s": float(tray[2][2]),
            "pocket_by_mass": {str(i): slot for i, slot in pockets.items()},
            "load_observations": {
                str(count): dict(row)
                for count, row in self.load_observations.items()
            },
        }
        self.progress.sample(
            "return_masses", t,
            eligible=(
                len(set(pockets.values())) == len(masses)
                and data.tray_path not in hand_contact
            ),
            stable=stable,
            matches=abs(extension) <= self.rules["pointer_tolerance_m"],
            evidence=evidence,
        )

    def result(self):
        return self.progress.result()
