"""Trusted iiwa physics, scale and fluid measurements."""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from model.process import Process, Scale
from model.robot import (ARM, BASE, FINGERS, GRIPPER, SUPPORT_ARM, SUPPORT_GRIPPER,
                         SUPPORT_FINGERS, CLOSED_GAP, OPEN_GAP, Control, Kinematics)
from model.scene import BODIES, LAB, PED, TOOLS
from model.visuals import Visuals
from scoring import Checks


class Workcell:
    def __init__(self, app, path, setup):
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import UsdGeom, UsdPhysics

        meta = setup["metadata"]
        self.hz=setup["physics_hz"]
        self.dt=1/self.hz
        self.spec=setup["process"]
        self.timeline=omni.timeline.get_timeline_interface()
        self.sim=SimulationManager
        self.tick=0
        self.process=Process(self.spec,self.hz)
        self.scale=Scale(self.spec,self.hz)
        self.contacts={}
        context=omni.usd.get_context()
        if not context.open_stage(str(path)):
            raise RuntimeError(f"Cannot reload {path}")
        # USD composition is synchronous here. RTX drains visual loading
        # in Recorder warmup while the physics clock is held.
        self.timeline.set_auto_update(False)
        self.stage=context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        if not self.stage or not self.stage.GetPrimAtPath("/World/Physics").IsValid():
            raise RuntimeError("The reloaded USD stage has no physics workcell")
        if [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]!=["/World/Physics"]:
            raise RuntimeError("The frozen workcell needs a single active physics scene")
        joints=[str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if joints!=[BASE]:
            raise RuntimeError(f"Frozen arm articulation roots: {joints}")
        self.arm_paths={str(p.GetPath()):str(p.GetPath()) for p in self.stage.Traverse()
                        if str(p.GetPath()).startswith(ARM+"/") and p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.dual=meta.get("dual_robot") or {}
        self.pose_paths=BODIES | {"finger_l":FINGERS[0],"finger_r":FINGERS[1],"hand":GRIPPER+"/body"}
        if self.dual.get("enabled"):
            self.pose_paths.update({"support_finger_l":SUPPORT_FINGERS[0],
                                    "support_finger_r":SUPPORT_FINGERS[1],
                                    "support_hand":SUPPORT_GRIPPER+"/body"})
        cache=UsdGeom.BBoxCache(0,["default","guide","render"])
        self.finger_boxes={}
        for n in (name for name in self.pose_paths if "finger_" in name):
            node=self.stage.GetPrimAtPath(self.pose_paths[n])
            box=None
            for p in node.GetChildren():
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    rr=cache.ComputeRelativeBound(p,node).ComputeAlignedRange()
                    box=np.array([rr.GetMin(),rr.GetMax()]) if box is None else np.array(
                        [np.minimum(box[0],rr.GetMin()),np.maximum(box[1],rr.GetMax())])
            self.finger_boxes[n]=box
        kin=Kinematics(self.stage)
        self.sim.switch_physics_engine("physx")
        tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
        if not tracked:
            self.sim.set_default_physics_scene("/World/Physics")
            tracked = [str(scene.prim.GetPath()) for scene in self.sim.get_physics_scenes()]
        if tracked != ["/World/Physics"]:
            raise RuntimeError(f"PhysX scene registration mismatch before play: {tracked}")
        print(f"P120 registered frozen PhysX scene {tracked[0]}", flush=True)
        self.timeline.play()
        self.timeline.commit_silently()
        self.sim.setup_simulation(dt=self.dt,device="cpu")
        active = [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if active != ["/World/Physics"]:
            raise RuntimeError(f"PhysX setup created an additional scene: {active}")
        # The same USD/PhysX pose synchronization is used for qualification
        # and recording so the two runs do not use different physics paths.
        self.sim.enable_fabric(False)
        self.sim.initialize_physics()
        physics_dt=self.sim.get_physics_dt("/World/Physics")
        print(f"P120 requested/engine dt {self.dt:.8f} / {physics_dt:.8f}",flush=True)
        if not math.isclose(physics_dt,self.dt,rel_tol=1e-5):
            raise RuntimeError("Active PhysX scene has an unexpected timestep")
        self.arm=Control(self.stage,kin)
        self.home=np.asarray(meta["home_q_rad"])
        self.arm.initialize(self.home)
        self.arms={"right":self.arm}
        self.homes={"right":self.home}
        if self.dual.get("enabled"):
            working,support=self.dual["working_side"],self.dual["support_side"]
            support_kin=Kinematics(self.stage,SUPPORT_ARM)
            support_arm=Control(self.stage,support_kin,view=self.arm.view)
            support_home=np.asarray(self.dual["arms"][support]["home_q_rad"])
            support_arm.initialize(support_home)
            self.arms={working:self.arm,support:support_arm}
            self.homes={working:self.home,support:support_home}
            if self.arm.view.num_dofs!=self.dual["expected_dof_count"]:
                raise RuntimeError("Assembled shared articulation does not expose the expected two-arm DOFs")
        self.rigids=RigidPrim(list(self.pose_paths.values()))
        self.key_by_path={p:n for n,p in self.pose_paths.items()}
        self.rigid_names=[self.key_by_path[str(p)] for p in self.rigids.paths]
        self.mass_bodies=RigidPrim(list(BODIES[n] for n in self.process.contents))
        self.mass_names=[self.key_by_path[str(p)] for p in self.mass_bodies.paths]
        self.masses=self.mass_bodies.get_masses().numpy().reshape(len(self.mass_names),-1)[:,0].copy()
        self.cached_loads=np.full(len(self.mass_names),np.nan)
        dynamic=sorted(set(self.arm_paths.values()) | set(BODIES.values()))
        static=[str(p.GetPath()) for p in self.stage.Traverse()
                if p.HasAPI(UsdPhysics.CollisionAPI) and (
                    str(p.GetPath()).startswith(PED+"/") or
                    str(p.GetPath()).startswith("/World/SupportPedestal/") or
                    str(p.GetPath()).startswith(TOOLS+"/spoon_rest/") or
                    str(p.GetPath()).startswith(TOOLS+"/salt_stopper_rest/") or
                    str(p.GetPath()) in {
                        LAB+"/StaticCollisionProxies/proxy_0049",
                        LAB+"/StaticCollisionProxies/proxy_0050",
                        LAB+"/StaticCollisionProxies/proxy_0051",
                    })]
        filters=sorted(set(dynamic)|set(static))
        self.contact_view=self.sim.get_physics_simulation_view().create_rigid_contact_view(
            dynamic,filter_patterns=[filters for _ in dynamic])
        self.sensors=list(map(str,self.contact_view.sensor_paths))
        if set(self.sensors)!=set(dynamic) or self.contact_view.filter_count!=len(filters):
            raise RuntimeError("PhysX contact matrix does not match the frozen bodies.")
        reported=self.contact_view.filter_paths
        if len(reported)==len(dynamic) and all(len(row)==len(filters) for row in reported):
            self.filters=[list(map(str,row)) for row in reported]
        elif len(reported)==len(dynamic)*len(filters):
            flat=list(map(str,reported))
            self.filters=[flat[i:i+len(filters)] for i in range(0,len(flat),len(filters))]
        elif len(reported)==len(filters) and set(map(str,reported))==set(filters):
            self.filters=[list(map(str,reported)) for _ in dynamic]
        else:
            raise RuntimeError(f"Unexpected contact filters: {reported}")
        self.boat_row=self.sensors.index(BODIES["boat"])
        self.pan_col=self.filters[self.boat_row].index(BODIES["pan"])
        self.read_objects()
        self.sync_loads()
        started=self.sim.get_simulation_time()
        warmup=math.ceil(.72*self.hz)
        for _ in range(warmup):
            for arm in self.arms.values():
                arm.command()
            self.sim.step(steps=1,update_fabric=False)
        self.read_objects()
        self.read_contacts()
        elapsed=self.sim.get_simulation_time()-started
        print(f"P120 physics warmup {warmup} steps, engine advanced {elapsed:.6f} s; "
              f"plate load {self.load_n:.6f} N",flush=True)
        if abs(elapsed-warmup*self.dt)>1e-4:
            raise RuntimeError("PhysX clock and commanded step count diverge")
        self.initial_poses={n:(p.copy(),r) for n,(p,r) in self.poses.items()}
        self.tare_rest=self.initial_poses["tare"][0].copy()
        tare_error=abs(self.load_n-self.masses[self.mass_names.index("boat")]*9.81)
        if tare_error>.001:
            raise RuntimeError(f"KERN plate force failed the empty-pan support check: {self.load_n:.6f} N")
        self.view = self.arm.view
        self.home = self.view.get_dof_positions().numpy()[0].copy()
        for side, arm in self.arms.items():
            expected,expected_rot = arm.kinematics.forward(self.homes[side])
            position,rotation = arm.pose()
            if np.linalg.norm(expected-position) > .009 or (rotation*expected_rot.inv()).magnitude() > .055:
                raise RuntimeError(f"Frozen {side} arm did not settle at its home")
            self.home[arm.arm] = self.homes[side]
            self.home[arm.jaws] = (OPEN_GAP-CLOSED_GAP)/2
        self.visuals = Visuals(self.stage,self.process)
        self.context = context
        self.configure_tools(setup, path.parent.parent/"benchmark.json")

    def configure_tools(self, setup, benchmark):
        paths = {v:k for k,v in setup["joints"].items()}
        self.names = [paths[str(path)] for path in self.view.dof_paths[0]]
        self.signs = {side:np.asarray(signs) for side,signs in setup["finger_signs"].items()}
        self.kinematic_chains = {side:SimpleNamespace(forward=self.forward(arm)) for side,arm in self.arms.items()}
        self.joint_limits = {}
        for side,arm in self.arms.items():
            names = setup["arms"][side]["joints"]
            self.joint_limits.update({name: [float(lo),float(hi)] for name,lo,hi in
                zip(names,arm.kinematics.lower,arm.kinematics.upper,strict=True)})
        self.checks = Checks(benchmark,self)

    @staticmethod
    def forward(arm):
        def pose(q):
            position,rotation = arm.kinematics.forward(q)
            matrix = np.eye(4)
            matrix[:3,:3] = rotation.as_matrix()
            matrix[:3,3] = position
            return matrix
        return pose

    def advance(self, q, dq, tick):
        self.sync_loads()
        for side,arm in self.arms.items():
            arm.target = q[arm.arm]
            arm.gap = CLOSED_GAP + float(q[arm.jaws].sum())
            arm.command()
            self.view.set_dof_position_targets(q[arm.jaws]*self.signs[side],dof_indices=arm.jaws)
        self.sim.step(steps=1,update_fabric=False)
        self.tick = tick
        self.read_objects()
        self.read_contacts()
        travel = float(np.dot(self.tare_rest-self.poses["tare"][0],[0.,-.1386,.9904]))
        press = max(value for side in self.arms for value in self.finger_force("tare",side))
        self.scale.observe(tick,self.load_n,travel,press)
        self.process.step(tick,self.poses,self.finger_stream)
        self.checks.observe()

    def read(self):
        return tuple(fn().numpy()[0] for fn in (self.view.get_dof_positions,self.view.get_dof_velocities,
                                                self.view.get_dof_efforts))

    def read_hands(self):
        poses,openings = {},{}
        for side,arm in self.arms.items():
            position,rotation = arm.pose()
            poses[side] = {"position_m":position.tolist(),"quaternion_wxyz":rotation.as_quat(scalar_first=True).tolist()}
            openings[side] = arm.current()[1]
        return poses,openings

    def update_usd(self):
        import omni.physx

        omni.physx.get_physx_interface().update_transformations(False,True,False,False)

    def refresh_visuals(self):
        self.process.salt_stock_state(self.poses)
        self.visuals.update(self.process,self.poses,self.scale)

    def close(self):
        self.timeline.stop()
        self.timeline.commit_silently()
        self.context.close_stage()

    def read_objects(self):
        positions,quats=self.rigids.get_world_poses()
        p=positions.numpy().astype(float)
        q=quats.numpy().astype(float)
        v=np.concatenate([a.numpy() for a in self.rigids.get_velocities()],axis=1).astype(float)
        if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(v).all():
            raise RuntimeError("PhysX returned non-finite observations")
        self.poses=dict(zip(self.rigid_names,zip(p,Rotation.from_quat(np.roll(q,-1,axis=1)))))
        self.velocities=dict(zip(self.rigid_names,v))

    def read_contacts(self):
        data=self.contact_view.get_contact_force_matrix(self.dt).numpy()
        self.load_n=float(abs(data[self.boat_row,self.pan_col,2]))
        norms=np.linalg.norm(data,axis=-1)
        result={}
        for i,j in np.argwhere(norms>.004):
            key=tuple(sorted((self.sensors[i],self.filters[i][j])))
            result[key]=max(result.get(key,0.),float(norms[i,j]))
        self.contacts=result

    def force(self,a,b):
        return self.contacts.get(tuple(sorted((a,b))),0.)

    def finger_force(self,name,side=None):
        path=BODIES[name]
        fingers=self.arms[side].kinematics.fingers if side is not None else FINGERS
        return [self.force(f,path) for f in fingers]

    def sync_loads(self):
        loads=np.array([self.process.contents[n].total/1000 for n in self.mass_names])
        changed=np.flatnonzero(np.abs(loads-self.cached_loads)>.00000010)
        if not np.isfinite(self.cached_loads).all():
            changed=np.arange(len(loads))
        if len(changed):
            self.mass_bodies.set_masses((self.masses[changed]+loads[changed])[:,None],indices=changed)
            self.cached_loads[changed]=loads[changed]

    def finger_stream(self,origin,landing):
        locations=np.linspace(origin,landing,5)
        margin=float("inf")
        for n,box in self.finger_boxes.items():
            p,r=self.poses[n]
            local=r.inv().apply(locations-p)
            outside=np.maximum(0.,np.maximum(box[0]-local,local-box[1]))
            margin=min(margin,float(np.linalg.norm(outside,axis=-1).min()))
        return margin-.0014

