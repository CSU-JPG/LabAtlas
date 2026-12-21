"""Frozen optical bench, physical LED buttons and measured projection."""

import numpy as np
from pathlib import Path

from scoring import Checks
from simbench.workcell.native_session import HZ, PandaWorkcell, launch

SIM = Path(__file__).resolve().parent


def wrist_camera(stage, path):
    from pxr import Gf, UsdGeom

    hand = UsdGeom.Camera.Define(stage, path)
    look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-.060, -.095, .045),
                                 Gf.Vec3d(.100, .012, -.010), Gf.Vec3d(0, 0, 1))
    hand.AddTransformOp().Set(look.GetInverse())
    hand.CreateFocalLengthAttr(12.0)
    hand.CreateHorizontalApertureAttr(20.955)
    review = UsdGeom.Camera.Get(stage, "/World/MigrationReview/Workbench")
    hand.CreateExposureAttr(review.GetExposureAttr().Get())
    hand.CreateClippingRangeAttr(Gf.Vec2f(.008, 80.0))
    return hand


class Workcell(PandaWorkcell):
    def __init__(self, app, path, setup):
        from isaacsim.core.experimental.prims import RigidPrim
        from model.optics import APPARATUS, Circuit, Projection

        super().__init__(app, path, setup)
        self.origin = np.array(setup["origin_m"])
        self.movers = RigidPrim([APPARATUS + "/" + p for p in ("Lens", "Screen", "Source/Power", "Source/Group")])
        arm = setup["arms"]["right"]
        self.hand = RigidPrim([arm["tcp"], *arm["fingers"]])
        self.circuit = Circuit(.0013, 1 / HZ)
        self.optics = Projection(self.stage)
        self.checks = Checks()
        self.geometry = (0, 0, float("inf"), 0, 0)
        for _ in range(HZ // 3):
            self.world.step(render=False)
        # Mount the sensor after the hand reaches the expert's recording pose.
        self.wrist = wrist_camera(self.stage, setup["cameras"]["right_arm"])
        self.wrist_transform = self.wrist.GetOrderedXformOps()[0]
        self.wrist_mount = self.wrist_transform.Get()
        self.measure()

    def measure(self):
        from model.optics import image_geometry

        lens, screen, power, group = self.movers.get_world_poses()[0].numpy()[:, 0] - self.origin[0]
        self.circuit.step({"Power": float(power) + .026, "Group": float(group) + .026})
        u = float(lens) + .001
        v = float(screen - lens) - .0017
        focus, blur, magnification = image_geometry(u, v, .1)
        self.geometry = u, v, focus, blur, magnification

    def refresh_visuals(self):
        from pxr import Gf

        # Fabric can retain the authored palm pose in USD while PhysX moves the hand.
        # Keep the original mount for calibration and render at its measured world pose.
        positions, quaternions = self.hand.get_world_poses()
        position = positions.numpy()[0].tolist()
        w, x, y, z = quaternions.numpy()[0].tolist()
        palm = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))))
        palm.SetTranslateOnly(Gf.Vec3d(*position))
        self.wrist.SetResetXformStack(True)
        self.wrist_transform.Set(self.wrist_mount * palm)

        _, _, focus, blur, magnification = self.geometry
        self.optics.step(self.circuit.group if self.circuit.illuminated else 0,
                         focus, magnification, blur, power_indicator=self.circuit.power_indicator)

    def rail_clearance(self):
        relative = self.hand.get_world_poses()[0].numpy() - self.origin
        relative[:, 0] -= np.clip(relative[:, 0], -.014, 1.132)
        return float(np.linalg.norm(relative - [0, -.041, .025], axis=1).min())

    def advance(self, q, dq, step):
        self.drive(q, dq)
        self.measure()
        if all(tracker.current is None for tracker in self.checks.trackers.values()):
            return
        speed = self.movers.get_velocities()[0].numpy()[:2, 0]
        clearance = self.rail_clearance() if self.checks.trackers["observe_final_image"].current is not None else None
        self.checks.observe(step, self.circuit.illuminated, self.geometry, speed, clearance)


def create_session(seed):
    return launch(SIM, seed, Workcell)
