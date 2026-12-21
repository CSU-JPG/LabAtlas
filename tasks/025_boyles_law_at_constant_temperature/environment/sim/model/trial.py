"""The source chamber initialization and position drive setup."""
import numpy as np
import math
from . import robot
from .chamber import Chamber
from .presentation import PressureGauge

class Trial:
    def __init__(self, stage, cfg, metadata):
        import omni.timeline
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import PhysxSchema, UsdPhysics

        self.cfg=cfg
        self.hz=cfg["physics_hz"]
        self.dt=1/self.hz
        self.tick=0
        self.sim=SimulationManager
        self.timeline=omni.timeline.get_timeline_interface()
        cell=stage.GetPrimAtPath("/World/Syringe")
        self.area=cell.GetAttribute("lab:pistonAreaM2").Get()
        self.zero=cell.GetAttribute("lab:barrelZeroM").Get()
        self.point=np.asarray(metadata["reachable_endpoint_poses"]["syringe_xyz_m"])
        a=cfg["apparatus"]
        self.goals=a["sample_barrel_volumes_ml"]
        self.gauge=PressureGauge(stage,a["pressure_gauge"],a["ambient_absolute_pressure_kpa"])
        self.air=Chamber(a["initial_barrel_volume_ml"],a["provisional_dead_volume_ml"],
                        a["ambient_temperature_c"],a["ambient_absolute_pressure_kpa"],
                        2*math.sqrt(self.area/math.pi),a["provisional_thermal_relaxation_s"])
        table="/World/Laboratory/"+cfg["bench"]["table_top"]
        if not stage.GetPrimAtPath(table).HasAPI(UsdPhysics.CollisionAPI):
            raise RuntimeError("Working surface has no collision")
        if sum(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())!=1:
            raise RuntimeError("Expected one active physics scene")
        body_paths=[str(cell.GetPath().AppendChild(n)) for n in ("BarrelAndBase","Plunger")]
        fingers=[p for side in robot.SIDES for p in robot.fingers(side)]
        for path in fingers+body_paths:
            p=stage.GetPrimAtPath(path)
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        kin={side:robot.Kinematics(stage,side) for side in robot.SIDES}

        self.sim.switch_physics_engine("physx")
        self.timeline.play()
        self.sim.setup_simulation(dt=self.dt,device=cfg["execution"]["physics_device"])
        self.sim.initialize_physics()
        self.sim.step(steps=1,update_fabric=False)
        self.system=Articulation(robot.ROOT)
        self.arms={side:robot.Arm(self.system,kin[side],metadata["arms"]["home_q_rad"][side])
                   for side in robot.SIDES}
        ids=[]
        targets=[]
        for arm in self.arms.values():
            ids.extend(arm.joints+arm.jaws)
            targets.extend([*arm.target,*[robot.travel(.055)]*2])
        # Initialize the articulation to the same authored frozen pose before capture.
        self.system.set_dof_positions(targets,dof_indices=ids)
        self.system.set_dof_velocities(0.)
        self.command(ids,targets)
        # Publish the identical frozen ready pose to the render side before
        # starting the recorded clock. Setting DOFs alone only touches PhysX.
        self.sim.step(steps=1,update_fabric=False)
        self.base,self.piston=(RigidPrim(path) for path in body_paths)
        self.contacts=self.sim.get_physics_simulation_view().create_rigid_contact_view(
            fingers,filter_patterns=[body_paths]*len(fingers))

    @staticmethod
    def position(body):
        return body.get_world_poses()[0].numpy()[0]

    def volume(self):
        return float((self.position(self.piston)[2]-self.position(self.base)[2]-self.zero)*self.area*1e6)
