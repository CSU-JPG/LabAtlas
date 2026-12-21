"""The approved scene's contact settling and instrument readback."""
import math
import numpy as np

from .clearance import Geometry, readback_paths
from .process import FlameTest
from .robot import ARM, BASE, FINGERS, Control, Kinematics
from .scene import PED, RACK, WIRE


class InitializedWorkcell:
    def __init__(self,app,path,cfg,meta):
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools

        self.app,self.cfg,self.meta = app,cfg,meta
        self.hz = cfg["physics_hz"]
        self.dt = 1/self.hz
        self.tick = 0
        self.all_contacts = set()
        self.chemistry = FlameTest(cfg["process"],self.dt)
        self.home = np.array(meta["home_q_rad"])
        context = omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"Cannot reload frozen scene {path}")
        self.sim = SimulationManager
        self.timeline = omni.timeline.get_timeline_interface()
        self.timeline.set_auto_update(False)
        approved = cfg["video"].get("approved_appearance")
        self.stage = context.get_stage()
        self.sim.switch_physics_engine("physx")
        if approved:
            tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
            if not tracked:
                self.sim.set_default_physics_scene("/World/Physics")
                tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
            if tracked != ["/World/Physics"]:
                raise RuntimeError(f"PhysX scene registration mismatch before play: {tracked}")
        self.timeline.play()
        self.timeline.commit_silently()
        self.sim.setup_simulation(dt=self.dt,device="cpu")
        if cfg["execution"]["record"]:
            self.sim.enable_fabric(False)
        self.sim.initialize_physics()
        if approved:
            print("Flame-test manual PhysX startup, before first settling step", flush=True)
        self.sim.step(steps=1,update_fabric=False)
        if approved:
            print("Flame-test first settling step executed", flush=True)

        self.arm = Control(self.stage,Kinematics(self.stage))
        self.arm.initialize(self.home)
        self.rigids = RigidPrim(readback_paths(self.stage))
        self.paths = [str(p) for p in self.rigids.paths]
        self.wire_index = self.paths.index(WIRE)
        self.geometry = Geometry(self.stage,meta,self.paths,cfg["process"],cfg["video"])

        tensor = self.sim.get_physics_simulation_view()
        self.contact_forces = tensor.create_rigid_contact_view(list(FINGERS),
                              filter_patterns=[[WIRE] for _ in FINGERS])
        self.contact_sensors = list(map(str,self.contact_forces.sensor_paths))
        if set(self.contact_sensors)!=set(FINGERS) or self.contact_forces.filter_count!=1:
            raise RuntimeError("No valid filtered WSG50-to-platinum contact tensor")

        def contact(headers, data):
            for h in headers:
                if h.num_contact_data:
                    pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0,h.actor1)))
                    self.all_contacts.add(pair)
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(contact)
        start = self.sim.get_simulation_time()
        if approved:
            print("Flame-test native contact tensors ready, starting physical settling", flush=True)
        for _ in range(round(.72*self.hz)):
            self.all_contacts.clear()
            self.arm.command()
            self.sim.step(steps=1,update_fabric=False)
        self.start_clock = self.sim.get_simulation_time()
        self.start_steps = self.sim.get_num_physics_steps()
        if not math.isclose(self.start_clock-start,round(.72*self.hz)*self.dt,abs_tol=1e-4):
            raise RuntimeError("PhysX timestep did not match the configuration")

        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.timeline.pause()
        self.timeline.commit_silently()
        InitializedWorkcell.read(self)
        self.sample()

    def read(self):
        positions,orientations = self.rigids.get_world_poses()
        self.positions = positions.numpy().astype(float)
        self.quats = np.roll(orientations.numpy().astype(float),-1,axis=1)
        vx,wx = self.rigids.get_velocities()
        self.wire_velocity = np.r_[vx.numpy()[self.wire_index],wx.numpy()[self.wire_index]]
        if not all(np.isfinite(a).all() for a in (self.positions,self.quats,self.wire_velocity)):
            raise RuntimeError("Non-finite physical state")

    def read_contact(self):
        pairs = []
        support = False
        for a,b in self.all_contacts:
            if a.startswith(WIRE) or b.startswith(WIRE):
                other = b if a.startswith(WIRE) else a
                if other.startswith(RACK):
                    support = True
                    continue
                if any(other.startswith(p) for p in FINGERS):
                    continue
            if a==BASE and b.startswith(PED) or b==BASE and a.startswith(PED):
                continue
            if a.startswith(ARM) or b.startswith(ARM) or a.startswith(WIRE) or b.startswith(WIRE):
                pairs.append([a,b])
        forces = self.contact_forces.get_contact_force_matrix(self.dt).numpy()[:,0,:]
        if not np.isfinite(forces).all():
            raise RuntimeError("Non-finite WSG50 contact response")
        pads = [float(np.linalg.norm(forces[self.contact_sensors.index(p)])) for p in FINGERS]
        return pads,support,sorted(pairs)
