"""Replay original Gen3 drives and measure the liquid process on physics ticks."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from model.appearance import apply_look_properties
from model.pour import PourGeometry
from model.process import LiquidProcess
from model.robot import ARM, CLOSED_GAP, FINGERS, OPEN_GAP, Control, Kinematics
from model.scene import BULBS, CUP, PIPE, SAMPLES, TUBE
from model.visuals import Visuals
from scoring import Checks


class Workcell:
    def __init__(self, app, path, setup):
        import carb
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, PhysicsSchemaTools, UsdPhysics

        self.context = omni.usd.get_context()
        self.timeline = omni.timeline.get_timeline_interface()
        if not self.context.open_stage(str(path)):
            raise RuntimeError(f"Cannot open the frozen workcell: {path}")
        self.stage = self.context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.sim = SimulationManager
        self.hz = setup["physics_hz"]
        body_paths = {
            **{name + "_Cup": CUP[name] for name in SAMPLES},
            **{name + "_Tube": TUBE[name] for name in SAMPLES},
            "Pipette": PIPE, "BulbLeft": BULBS[0], "BulbRight": BULBS[1],
        }
        robot_bodies = [str(p.GetPath()) for p in self.stage.Traverse()
                        if str(p.GetPath()).startswith(ARM + "/") and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for prim_path in (*body_paths.values(), *robot_bodies):
            PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(prim_path)).CreateThresholdAttr(0.0)
        self.kin = Kinematics(self.stage)
        self.timeline.set_auto_update(False)
        self.sim.switch_physics_engine("physx")
        tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
        if not tracked:
            self.sim.set_default_physics_scene("/World/Physics")
            tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
        if tracked != ["/World/Physics"]:
            raise RuntimeError(f"Unexpected physics scenes: {tracked}")
        self.timeline.play()
        self.timeline.commit_silently()
        self.sim.setup_simulation(dt=1 / self.hz, device="cpu")
        self.sim.initialize_physics()
        baseline = self.sim.get_num_physics_steps()
        self.sim.step(steps=1, update_fabric=False)
        self.arm = Control(self.stage,self.kin)
        self.robot_view = self.arm.view
        meta = setup["metadata"]
        self.arm.initialize(meta["home_q_rad"])
        self.view = RigidPrim(list(body_paths.values()))
        path_names = {path: name for name, path in body_paths.items()}
        self.body_names = [path_names[path] for path in self.view.paths]
        for _ in range(360):
            self.arm.command()
            self.sim.step(steps=1, update_fabric=False)
        apply_look_properties(self.stage, path.with_name("appearance.usdc"))
        if self.stage.GetCompositionErrors() or self.sim.get_num_physics_steps() != baseline + 361:
            raise RuntimeError("Frozen workcell startup did not preserve the original settling ticks")
        settings = carb.settings.get_settings()
        look = setup["render_appearance"]
        for name, value in (("post/tonemap/op",4),("post/tonemap/filmIso",look["film_iso"]),
                            ("rtpt/maxBounces",look["max_bounces"]),
                            ("rtpt/maxSpecularAndTransmissionBounces",look["max_bounces"])):
            settings.set("/rtx/" + name, value)
        names_by_path = {path: name for name, path in setup["joints"].items()}
        self.names = [names_by_path[str(path)] for path in self.robot_view.dof_paths[0]]
        self.home = self.robot_view.get_dof_positions().numpy()[0].copy()
        self.home[self.arm.arm] = meta["home_q_rad"]
        self.home[self.arm.jaws] = (OPEN_GAP - CLOSED_GAP)/2
        self.signs = np.asarray(setup["finger_signs"]["right"])
        self.kinematic_chains = {"right": SimpleNamespace(forward=self.forward)}
        self.joint_limits = {name: [float(lo), float(hi)] for name,lo,hi in
                             zip(setup["arms"]["right"]["joints"],self.kin.lower,self.kin.upper,strict=True)}
        self.poses = self.read_objects()
        initial_q, _ = self.arm.current()
        expected, expected_rot = self.kin.forward(initial_q)
        actual, actual_rot = self.arm.pose()
        if np.linalg.norm(expected - actual) > .0015 or (actual_rot * expected_rot.inv()).magnitude() > .015:
            raise RuntimeError("Frozen Gen3 forward kinematics disagree with the measured TCP")
        self.contacts = set()

        def report_contacts(headers, data):
            for header in headers:
                if header.num_contact_data:
                    actors = (header.actor0,header.actor1)
                    paths = (str(PhysicsSchemaTools.intToSdfPath(actor)) for actor in actors)
                    self.contacts.add(tuple(sorted(paths)))

        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(report_contacts)
        self.model = LiquidProcess(setup["metal_process"], meta, PourGeometry(self.stage,robot_bodies))
        self.visuals = Visuals(self.stage,self.model)
        self.visuals.update(self.model,self.poses)
        self.checks = Checks(path.parents[0].parent/"benchmark.json", self.hz, self.model, self.poses)

    def read_objects(self):
        positions, quats = (arr.numpy().astype(float) for arr in self.view.get_world_poses())
        rotations = Rotation.from_quat(np.roll(quats,-1,axis=1))
        return {name:(p,r) for name,p,r in zip(self.body_names,positions,rotations,strict=True)}

    def advance(self, q, dq, tick):
        self.contacts.clear()
        self.arm.target = q[self.arm.arm]
        self.arm.command(q[self.arm.jaws] * self.signs)
        self.sim.step(steps=1,update_fabric=False)
        self.poses = self.read_objects()
        self.model.advance(tick,self.poses)
        touching = any(tuple(sorted((finger,body))) in self.contacts
                       for finger in FINGERS for body in (PIPE,*BULBS))
        self.checks.observe(tick,self.poses,dropper_contact=touching)
        if tick % (self.hz//24) == 0:
            self.visuals.update(self.model,self.poses)

    def forward(self, q):
        position, rotation = self.kin.forward(q)
        matrix = np.eye(4)
        matrix[:3, :3] = rotation.as_matrix()
        matrix[:3, 3] = position
        return matrix

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.robot_view.get_dof_positions,
                     self.robot_view.get_dof_velocities,self.robot_view.get_dof_efforts))

    def read_hands(self):
        position, rotation = self.arm.pose()
        return {"right": {"position_m": position.tolist(), "quaternion_wxyz":rotation.as_quat(scalar_first=True).tolist()}}, \
               {"right": self.arm.current()[1]}

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.visuals.update(self.model,self.poses)

    def close(self):
        self.subscription = None
        self.timeline.stop()
        self.timeline.commit_silently()
        self.context.close_stage()
