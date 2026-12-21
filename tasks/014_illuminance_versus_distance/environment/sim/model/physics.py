"""Standalone Isaac Sim 6.2 PhysX runtime wrapper for illuminance_distance."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import omni.physx
import omni.usd
from isaacsim.core.api import SimulationContext
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom

from .stage import METER_BODY, ROBOT_GEOM


class Runtime:
    def __init__(self, app, scene_file: Path, hz: int):
        self.app = app
        self.hz = int(hz)
        self.steps = 0
        self.contacts: set[tuple[str, str]] = set()
        self.shape_contacts: set[tuple[str, str]] = set()
        self.contact_actors: dict[tuple[str, str], tuple[str, str]] = {}

        self.ctx = omni.usd.get_context()
        self.ctx.open_stage(str(Path(scene_file).resolve()))
        for _ in range(15):
            app.update()
        self.stage = self.ctx.get_stage()
        assert self.stage is not None and not self.stage.GetCompositionErrors()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())

        SimulationManager.switch_physics_engine("physx")
        SimulationManager.enable_fabric(False)
        self.sim = SimulationContext(
            physics_dt=1.0 / self.hz,
            rendering_dt=1.0 / 24.0,
            stage_units_in_meters=1.0,
            physics_prim_path="/World/Physics",
            backend="numpy",
            device="cpu",
        )
        self.sim.initialize_physics()
        self.sim.play()

        self.live = omni.physx.get_physx_interface()
        self._poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._velocities: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._tracked: set[str] = {METER_BODY, f"{ROBOT_GEOM}/base_link"}
        self.sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
            self._contact_callback
        )

    def pose(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (xyz, quat_wxyz) from live PhysX rigid body transform."""
        if path not in self._poses:
            val = self.live.get_rigidbody_transformation(path)
            if not val["ret_val"]:
                raise RuntimeError(f"PhysX did not expose rigid body {path}")
            self._poses[path] = (
                np.array(val["position"], dtype=float),
                np.asarray(val["rotation"], dtype=float)[[3, 0, 1, 2]],
            )
        return self._poses[path]

    def velocity(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        self._tracked.add(path)
        if path not in self._velocities:
            return np.full(3, math.inf), np.full(3, math.inf)
        return self._velocities[path]

    def _contact_callback(self, headers, data) -> None:
        for h in headers:
            actors = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1)))
            shapes = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.collider0, h.collider1)))
            if h.type == omni.physx.bindings._physx.ContactEventType.CONTACT_LOST:
                self.shape_contacts.discard(shapes)
                self.contact_actors.pop(shapes, None)
            else:
                self.shape_contacts.add(shapes)
                self.contact_actors[shapes] = actors
        self.contacts = set(self.contact_actors.values())

    def clear_pose_cache(self) -> None:
        self._poses.clear()

    def step(self) -> None:
        previous = {k: self.pose(k) for k in self._tracked} if self.steps else {}
        self.sim.step(render=False)
        self.steps += 1
        self._poses.clear()
        for key, (p0, q0) in previous.items():
            p1, q1 = self.pose(key)
            w = float(q1 @ q0)
            v = q0[0] * q1[1:] - q1[0] * q0[1:] - np.cross(q1[1:], q0[1:])
            if w < 0.0:
                w = -w
                v = -v
            norm = float(np.linalg.norm(v))
            omega = (2.0 * self.hz * math.atan2(norm, w) / norm) * v if norm > 1e-12 else np.zeros(3)
            self._velocities[key] = ((p1 - p0) * self.hz, omega)

    def render_probe(self, orchestrator):
        from omni.timeline import get_timeline_interface
        from simbench.runtime.cameras import render_without_physics

        timeline = get_timeline_interface()
        was_playing = timeline.is_playing()
        if was_playing:
            timeline.pause()
            timeline.commit()
        try:
            render_without_physics(orchestrator,timeline,SimulationManager.get_simulation_time,6)
        finally:
            if was_playing:
                timeline.play()
                timeline.commit()

    def stop(self):
        self.sub = None
        self.sim.stop()
        self.sim.clear_instance()
