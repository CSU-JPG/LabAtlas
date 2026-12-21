"""Native dummy-tube handling and the simulated instrument controls."""

import math
from pathlib import Path

import numpy as np

from scoring import Checks, CLOSED_DEG
from simbench.workcell.native_session import DT, HZ, PandaWorkcell, launch

SIM = Path(__file__).resolve().parent
BASE = "/World/Experiment"
BODY = BASE + "/Cycler/T100/Body"
LID = BASE + "/Cycler/T100/Lid"
TUBES = {sample: BASE + f"/Tube{sample}/PCRTube" for sample in ("A", "B")}
BUTTON = BODY + "/TouchPanel/StartTouch"
LCD = BASE + "/Cycler/LCDDisplay/Texture"
DRIVE_PROFILES = {
    "gentle": "Limit both grippers to 0.6 N per finger.",
    "steady": "Limit the left gripper to 1.0 N and the right gripper to 0.6 N per finger.",
    "firm_left": "Limit the left gripper to 7.2 N and the right gripper to 0.6 N per finger.",
}
LEFT_FORCE = {"gentle": .6, "steady": 1., "firm_left": 7.2}


class Workcell(PandaWorkcell):
    drive_profiles = DRIVE_PROFILES

    def __init__(self, app, path, setup):
        import omni.physx
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.kit.async_engine import run_coroutine
        from pxr import UsdGeom, UsdPhysics

        self.profile = "gentle"
        self.setup = setup
        future = run_coroutine(self.open_stage(path))
        while not future.done():
            app.update()
        future.result()
        self.art = Articulation(setup["articulation"])
        by_path = {v: k for k, v in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.art.dof_paths[0]]
        self.indices = {n: i for i, n in enumerate(self.names)}
        self.fingers = {side: [self.indices[n] for n in pair] for side, pair in setup["finger_joints"].items()}
        self.arm_indices = [i for i in range(len(self.names)) if all(i not in f for f in self.fingers.values())]
        self.arm_caps = np.array([87. if int(self.names[i][-1]) <= 4 else 12. for i in self.arm_indices])
        q = np.array([[setup["home"][name] for name in self.names]], dtype=np.float32)
        self.art.set_dof_positions(q)
        self.art.set_dof_position_targets(q)
        self.home = q[0]
        for _ in range(round(.75 * HZ)):
            compensation = self.gravity()
            caps = np.maximum(self.arm_caps - abs(compensation[0, self.arm_indices]), 0.)
            self.art.set_dof_max_efforts(caps[None, :], dof_indices=self.arm_indices)
            self.art.set_dof_efforts(compensation)
            SimulationManager.step()

        self.body = RigidPrim([*TUBES.values(), LID])
        self.tube_prims = [self.stage.GetPrimAtPath(path) for path in TUBES.values()]
        self.hinge = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(LID + "Hinge"), "angular")
        self.lcd = self.stage.GetPrimAtPath(LCD).GetAttribute("inputs:file")
        self.status = "ready"
        self.started_at = None
        self.checks = Checks(setup["targets"])
        self.start_touch = False
        self.previous_start_touch = False
        self.held = set()
        self.path_cache = {}
        panel = UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(BUTTON))
        self.button_inverse = panel.GetInverse()
        self.contacts = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.on_contact)
        self.update_device("ready")

    async def open_stage(self, path):
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.timeline import get_timeline_interface

        context = omni.usd.get_context()
        ok, error = await context.open_stage_async(str(path))
        if not ok:
            raise RuntimeError(f"Cannot open frozen workcell: {error}")
        self.stage = context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(f"Invalid frozen stage: {self.stage.GetCompositionErrors()}")
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        SimulationManager.switch_physics_engine("physx")
        self.world = World(physics_dt=DT, rendering_dt=1 / 24,
                           stage_units_in_meters=1, physics_prim_path="/physicsScene")
        await self.world.initialize_simulation_context_async()
        SimulationManager.enable_fabric(False)
        await self.world.reset_async()
        timeline = get_timeline_interface()
        timeline.pause()
        timeline.commit()

    def gravity(self):
        effort = self.art.get_dof_gravity_compensation_forces().numpy().copy()
        effort[:, self.arm_indices] = np.clip(effort[:, self.arm_indices], -self.arm_caps, self.arm_caps)
        for fingers in self.fingers.values():
            effort[:, fingers] = 0.
        return effort

    def set_profile(self, profile):
        self.profile = profile

    def on_contact(self, headers, data):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import Gf, PhysicsSchemaTools

        def path(value):
            if value not in self.path_cache:
                self.path_cache[value] = str(PhysicsSchemaTools.intToSdfPath(value))
            return self.path_cache[value]

        for header in headers:
            a, b = (path(header.actor0), path(header.actor1))
            if not any(p.startswith("/World/DualArm/") and "finger" in p for p in (a, b)):
                continue
            if BODY in (a, b):
                if header.type == ContactEventType.CONTACT_LOST:
                    continue
                if not any(path(collider).startswith(BUTTON + "/")
                           for collider in (header.collider0, header.collider1)):
                    continue
                for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                    contact = data[i]
                    if np.linalg.norm(contact.impulse) < 1e-10:
                        continue
                    x, y, z = self.button_inverse.Transform(Gf.Vec3d(*contact.position))
                    # Use the physical screen hit box, accepting either fingertip.
                    if abs(x) <= .0215 and abs(y) <= .0095 and abs(z - .0005) <= .0015:
                        self.start_touch = True
            elif header.type != ContactEventType.CONTACT_LOST and header.num_contact_data:
                for sample, tube in TUBES.items():
                    if tube in (a, b):
                        self.held.add(sample)

    def update_device(self, status):
        from pxr import Sdf

        self.status = status
        self.lcd.Set(Sdf.AssetPath(str(SIM / "scene" / self.setup["display"][status])))
        locked = status in ("running", "cooling")
        self.hinge.GetStiffnessAttr().Set(200. if locked else 0.)
        self.hinge.GetDampingAttr().Set(8. if locked else .15)
        self.hinge.GetMaxForceAttr().Set(20. if locked else .3)
        self.hinge.GetTargetPositionAttr().Set(0.)

    def advance(self, q, dq, tick):
        from isaacsim.core.simulation_manager import SimulationManager
        from scipy.spatial.transform import Rotation

        effort = self.gravity()
        maximum = np.empty_like(effort)
        maximum[:, self.arm_indices] = np.maximum(self.arm_caps - abs(effort[:, self.arm_indices]), 0.)
        maximum[:, self.fingers["left"]] = LEFT_FORCE[self.profile]
        maximum[:, self.fingers["right"]] = .6
        self.art.set_dof_max_efforts(maximum)
        self.art.set_dof_efforts(effort)
        self.art.set_dof_position_targets(q[None, :])
        self.art.set_dof_velocity_targets(dq[None, :])
        self.held.clear()
        self.start_touch = False
        SimulationManager.step()
        if all(tracker.current is None for tracker in self.checks.trackers.values()):
            return
        points, quats = (value.numpy() for value in self.body.get_world_poses())
        velocity = self.body.get_velocities()[0].numpy()
        rotations = Rotation.from_quat(quats, scalar_first=True).as_matrix()
        lid_deg = math.degrees(math.atan2(rotations[-1, 2, 1], rotations[-1, 1, 1]))
        tubes = {sample: {"position_m": points[i].tolist(),
                          "tilt_deg": math.degrees(math.acos(float(np.clip(rotations[i, 2, 2], -1, 1)))),
                          "speed_m_s": float(np.linalg.norm(velocity[i])),
                          "sealed": bool(self.tube_prims[i].GetAttribute("sample:sealed").Get()),
                          "held": sample in self.held}
                 for i, sample in enumerate(TUBES)}
        press_started = self.start_touch and not self.previous_start_touch
        self.previous_start_touch = self.start_touch
        started = False
        if self.started_at is None:
            if (self.checks.trackers["close_lid"].current is None and press_started
                    and abs(lid_deg) <= CLOSED_DEG and all(
                    self.checks.placement(tubes, sample, "well", tick=tick)[0] for sample in TUBES)):
                self.started_at = tick
                started = True
                self.update_device("running")
        elif self.status != "complete":
            elapsed = tick - self.started_at
            if elapsed >= 25 * HZ:
                self.update_device("complete")
            elif elapsed >= 22 * HZ and self.status == "running":
                self.update_device("cooling")
        self.checks.observe(tick, lid_deg, tubes, self.status, started)

    def close(self):
        self.contacts = None
        super().close()


def create_session(seed):
    return launch(SIM, seed, Workcell)
