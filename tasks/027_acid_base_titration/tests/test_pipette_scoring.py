"""CPU integration of physical inventory and Harbor scoring at 240 Hz."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
try:
    from pxr import Usd
except ImportError:
    Usd = None

SIM = Path(__file__).resolve().parents[1] / "environment" / "sim"
sys.path.insert(0, str(SIM))
if Usd is not None:
    from model.pipettor_interface import set_volume
    from model.pipette_metering import PipetteStrokeCycle
    from model.process import MaterialState, TitrationProcess
    from scoring import Checks, CRITERIA

# Native tip positions, resting displacement and stop readbacks from
ABOVE_ACID = np.array([-.17533910274505615, -.8873335719108582, 1.0196533203125])
IN_ACID = np.array([-.1736517697572708, -.8941022753715515, .8756300210952759])
ABOVE_FLASK = np.array([-.23520082235336304, -.8124335408210754, 1.0115505456924438])
FIRST_STOP = -.007700605864266352
RETURNED = -.00010005372568233639
DISPENSE_FIRST = -.007806824159567793
DISPENSE_SECOND = -.01170461436766812


@unittest.skipUnless(
    Usd is not None and (SIM / "scene" / "initial_scene.usdc").is_file(),
    "Requires OpenUSD (pxr) and staged scene",
)
class PipetteChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str(SIM / "scene" / "initial_scene.usdc"))
        cls.metadata = json.loads((SIM / "scene" / "initial_scene.json").read_text())
        cls.stage.SetEditTarget(cls.stage.GetSessionLayer())
        pipettor = cls.metadata["objects"]["Pipettor"]["path"] + "/Pipettor"
        set_volume(cls.stage, pipettor, cls.metadata["configuration"]["task"]["experiment"]["aliquot_ml"])

    def setUp(self):
        # Supply measured pose/joint samples instead of starting PhysX. advance()
        # still detects immersion and the catcher, meters flow, transfers liquid
        # and verifies conservation before the normal scoring observation.
        p = object.__new__(TitrationProcess)
        self.process = p
        p.stage, p.meta, p.views = self.stage, self.metadata, {}
        tip_joint_path = p.meta["objects"]["Pipettor"]["path"] + "/Pipettor/Physics/TipAttachment"
        p._tip_joint_enabled = p.stage.GetPrimAtPath(tip_joint_path).GetAttribute("physics:jointEnabled")
        p._tip_broken = False
        p._tip_events = None
        p.parameters = p.meta["configuration"]["task"]["experiment"]
        p.states = {name: MaterialState(**item.get("initial", {}))
                    for name, item in p.meta["objects"].items() if "capacity_ml" in item}
        p.states["PipetteLiquid"] = MaterialState()
        p.spill = MaterialState()
        p.time_s, p.events = 0., []
        for key, member in (("volume_ml", "volume"), ("liquid_mass_kg", "liquid_mass"),
                            ("acid_mol", "acid"), ("base_mol", "base")):
            setattr(p, "_baseline_" + member, sum(getattr(s, key) for s in p.states.values()))
        p.pipette_meter = PipetteStrokeCycle()
        p.pipette_plunger_m, p.aspiration_source = 0., None
        p.mass_model = p.wash_contacts = None
        p.indicator_armed = True
        p.visual_elapsed = 0.
        p.publish = lambda: None
        p.valve_angle_deg = lambda: 0.
        self.tip, self.displacement = ABOVE_ACID.copy(), 0.
        p._native_pose = lambda name: (self.tip, None)
        p._joint_displacement = lambda body, joint: self.displacement if joint.endswith("/Plunger") else 0.
        def tip_matrix(path):
            self.assertTrue(path.endswith("/Tip"))
            matrix = np.eye(4)
            matrix[:3, 3] = self.tip
            return matrix
        p._body_matrix = tip_matrix
        self.checks = Checks({"process": p}, .1, .5)

    def tick(self, tip, displacement):
        self.tip, self.displacement = tip, displacement
        self.process.advance(1 / 240)
        self.checks.observe()
        return len(self.checks.passed)

    def align_and_prepress(self):
        self.assertEqual(self.tick(ABOVE_ACID, 0.), 1)
        self.assertEqual(self.tick(ABOVE_ACID, FIRST_STOP), 1)
        self.assertEqual(self.tick(IN_ACID, FIRST_STOP), 1)

    def draw_and_withdraw(self):
        self.align_and_prepress()
        self.assertEqual(self.tick(IN_ACID, -.0007), 1)
        self.assertGreater(self.process.states["PipetteLiquid"].volume_ml, 4.5)
        self.assertEqual(self.tick(IN_ACID, RETURNED), 1)
        self.assertAlmostEqual(self.process.states["PipetteLiquid"].volume_ml, 5.)
        self.assertEqual(self.tick(ABOVE_ACID, RETURNED), 2)

    def test_expert_readbacks_and_order(self):
        self.draw_and_withdraw()
        self.assertEqual(self.tick(ABOVE_FLASK, RETURNED), 3)
        self.assertEqual(self.tick(ABOVE_FLASK, DISPENSE_FIRST), 3)
        self.assertEqual(self.tick(ABOVE_FLASK, DISPENSE_SECOND), 4)
        evidence = self.checks.passed
        self.assertGreater(evidence[CRITERIA[1]]["tip_above_liquid_m"], 0.)
        self.assertEqual(evidence[CRITERIA[2]]["catch_receiver"], "Flask1")
        self.assertAlmostEqual(evidence[CRITERIA[3]]["sample_delivered_ml"], 5.)
        self.assertAlmostEqual(evidence[CRITERIA[3]]["pipette_residual_ml"], 0.)
        self.assertTrue(evidence[CRITERIA[3]]["second_stop_blowout_into_flask"])

    def test_burette_placement_is_credited_independently(self):
        p = self.process
        self.tip = ABOVE_ACID + np.array([.1, 0., 0.])
        original_opening = p.opening
        p.opening = lambda name: np.zeros(3) if name == "Flask1" else original_opening(name)
        p.point = lambda name, offset: np.array([0., 0., .1])
        p._burette_reading = lambda: {"calibrated_reading_ml": .25}

        self.checks.observe()
        result = self.checks.result()
        checks = result["scoring_checks"]

        self.assertEqual(result["scoring_policy"], "independent_progress")
        self.assertFalse(checks[CRITERIA[0]]["passed"])
        self.assertTrue(checks[CRITERIA[4]]["passed"])
        self.assertTrue(all(check["evidence"]["status"] != "blocked" for check in checks.values()))

    def test_broken_tip_cannot_aspirate(self):
        self.align_and_prepress()
        self.assertTrue(self.process._tip_joint_enabled.Get())
        # PhysX can break the constraint while the authored USD flag stays on.
        self.process._tip_broken = True
        self.assertFalse(self.process.tip_attached())
        self.assertEqual(self.tick(IN_ACID, RETURNED), 1)
        self.assertEqual(self.process.states["PipetteLiquid"].volume_ml, 0.)
        self.assertIsNone(self.process.aspiration_source)

    def test_alignment_above_acid_mouth(self):
        mouth = self.process.opening("AcidBottle")
        for tip in (mouth - [0, 0, .0025], mouth, mouth + [.03, 0, .02]):
            self.assertEqual(self.tick(tip, 0.), 0)
        self.assertEqual(self.tick(ABOVE_ACID, 0.), 1)

    def test_immersed_first_press(self):
        self.assertEqual(self.tick(ABOVE_ACID, 0.), 1)
        self.assertEqual(self.tick(IN_ACID, FIRST_STOP), 1)
        self.assertEqual(self.tick(IN_ACID, RETURNED), 1)
        self.assertAlmostEqual(self.process.states["PipetteLiquid"].volume_ml, 5.)
        self.assertEqual(self.tick(ABOVE_ACID, RETURNED), 1)

    def test_immersed_return_with_insufficient_volume(self):
        pipettor = self.metadata["objects"]["Pipettor"]["path"] + "/Pipettor"
        self.addCleanup(set_volume, self.stage, pipettor, self.checks.target_ml)
        set_volume(self.stage, pipettor, 3.50)
        self.align_and_prepress()

        self.assertEqual(self.tick(IN_ACID, -.0007), 1)
        self.assertEqual(self.tick(IN_ACID, RETURNED), 1)
        self.assertEqual(self.tick(ABOVE_ACID, RETURNED), 1)
        check = self.checks.result()["scoring_checks"][CRITERIA[1]]
        self.assertFalse(check["passed"])
        self.assertTrue(check["evidence"]["return_completed_in_acid"])
        self.assertAlmostEqual(check["evidence"]["acid_aspirated_ml"], 3.50)

    def test_withdrawal_before_rest(self):
        self.align_and_prepress()
        self.assertEqual(self.tick(IN_ACID, -.0007), 1)
        self.assertGreater(self.process.states["PipetteLiquid"].volume_ml, 4.5)
        self.assertEqual(self.tick(ABOVE_ACID, RETURNED), 1)

    def test_interrupted_return_then_reimmersion(self):
        self.align_and_prepress()
        self.assertEqual(self.tick(IN_ACID, -.001), 1)
        self.assertEqual(self.tick(ABOVE_ACID, -.0007), 1)
        self.assertEqual(self.tick(IN_ACID, RETURNED), 1)
        self.assertGreater(self.process.states["PipetteLiquid"].volume_ml, 4.5)
        self.assertEqual(self.tick(ABOVE_ACID, RETURNED), 1)

    def test_receiver_below_mouth_and_intercepted_stream(self):
        self.draw_and_withdraw()
        p = self.process
        below = p.opening("Flask1") - [0, 0, .0025]
        self.assertIsNone(p._receiver(below))
        self.assertEqual(self.tick(below, RETURNED), 2)
        original = p.opening
        p.opening = lambda name: ABOVE_FLASK - [0, 0, .002] if name == "Beaker1" else original(name)
        self.assertEqual(p._receiver(ABOVE_FLASK), "Beaker1")
        self.assertEqual(self.tick(ABOVE_FLASK, RETURNED), 2)
        p.opening = original
        self.assertEqual(self.tick(ABOVE_FLASK, RETURNED), 3)

    def test_partial_blowout_and_wrong_receiver_at_second_stop(self):
        self.draw_and_withdraw()
        self.assertEqual(self.tick(ABOVE_FLASK, RETURNED), 3)
        self.assertEqual(self.tick(ABOVE_FLASK, -.0095), 3)
        self.assertAlmostEqual(self.checks.dispensed_ml, 4.9175)
        self.assertAlmostEqual(self.process.states["PipetteLiquid"].volume_ml, .0825)
        self.assertEqual(self.tick(ABOVE_ACID, DISPENSE_SECOND), 3)
        self.assertEqual(self.process.events[-1]["destination"], "AcidBottle")
        self.assertEqual(self.tick(ABOVE_FLASK, DISPENSE_SECOND), 3)


if __name__ == "__main__":
    unittest.main()
