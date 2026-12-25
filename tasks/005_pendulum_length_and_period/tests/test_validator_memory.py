"""Offline regression tests for bounded task 005 validator history."""
from pathlib import Path
import sys
import unittest

import numpy as np

SIM = Path(__file__).resolve().parents[1] / "environment" / "sim"
sys.path.insert(0, str(SIM))

from model import validate_cable  # noqa: E402


def _make_validator():
    v = object.__new__(validate_cable.Validator)
    v.dt = 1.0 / 480.0
    v.mode = "short_preparation"
    v.arms = ("left", "right")
    v.bob_hands = ("left",)
    v.wheel_hands = ("right",)
    v.fingers = {
        "left": ["/World/Robot/left_finger_0", "/World/Robot/left_finger_1"],
        "right": ["/World/Robot/right_finger_0", "/World/Robot/right_finger_1"],
    }
    v.paths = {"bob": "/World/Pendulum/bob", "drum": "/World/Pendulum/drum"}
    v.root = "/World/Pendulum"
    v.robot_root = "/World/Robot"
    v.lift_root = "/World/Lift"
    v.fixed_paths = {}
    v._adjacent = set()
    v._dynamic_paths = set()
    v._fixed_helpers = set()
    v._touch = {}
    v._cursor = 0
    v._robot_indices = {
        "left": {"arm": list(range(7))},
        "right": {"arm": list(range(7, 14))},
    }
    v.trials = [v._empty_trial(0), v._empty_trial(1)]
    v._init_history()
    return v


class ValidatorMemoryTests(unittest.TestCase):
    def test_rows_are_bounded_and_preserve_stability_window_and_extrema(self):
        v = _make_validator()
        required = round(v.STABILITY_WINDOW_S / v.dt) + 1
        self.assertGreaterEqual(v._row_window_size(), required)

        for step in range(600):
            vel = np.full(14, 0.1)
            acc = np.full(14, 0.2)
            if step == 2:
                vel[0] = 9.5
                acc[8] = 17.25
            row = {
                "step": step,
                "time_s": step * v.dt,
                "robot": {"velocity": vel.tolist(), "acceleration": acc.tolist() if step > 0 else None},
            }
            v._record_arm_extrema(row)
            v.rows.append(row)

        self.assertEqual(len(v.rows), v._row_window_size())
        self.assertEqual(v.rows[-1]["step"], 599)
        self.assertGreaterEqual(len(list(v.rows)), required)
        self.assertAlmostEqual(float(v._max_velocity["left"][0]), 9.5)
        self.assertAlmostEqual(float(v._max_acceleration["right"][1]), 17.25)

    def test_contacts_are_drained_and_bounded_while_tracking_failures(self):
        v = _make_validator()
        v.trials[0]["free_start"] = {"time_s": 0.0}
        for i in range(500):
            t = i * v.dt
            actor0 = "/World/Robot/left_finger_0" if i == 0 else "/World/Robot/unexpected_link"
            v._pending_contacts.append({
                "step": i,
                "time_s": t,
                "validator_mode": "short_free",
                "actor0": actor0,
                "actor1": "/World/Pendulum/bob",
                "positive_impulse": True,
            })
        v._consume_contacts()

        self.assertEqual(v._pending_contacts, [])
        self.assertEqual(len(v.contacts), 64)
        self.assertEqual(v._cursor, 500)
        self.assertEqual(len(v.unexpected_contacts), 256)
        self.assertEqual(len(v.trials[0]["free_contact_indices"]), 256)
        self.assertIn("unexpected_robot_or_mechanism_contact", v.failures)
        self.assertIn(("bob", "any"), v._touch)


if __name__ == "__main__":
    unittest.main()
