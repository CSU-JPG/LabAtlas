"""PhysX stepping and observations for the Panda and the installed instruments."""
import numpy as np
import omni.physics.tensors as tensors
import omni.physx
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

from .scene import HAND, LEADS, PIN, ROBOT, TABLE, WORLD, interface, point

FINGERS = tuple(ROBOT + "/panda_" + side + "finger" for side in ("left", "right"))

def transform(pose, local):
    return pose[:3] + Rotation.from_quat(pose[3:]).apply(local)


class Cell:
    def __init__(self, scene, config):
        self.config = config
        self.dt = 1 / config["frequency_hz"]
        self.context = omni.usd.get_context()
        if not self.context.open_stage(str(scene)):
            raise RuntimeError(f"Cannot open {scene}")
        self.stage = self.context.get_stage()
        if self.stage.GetCompositionErrors():
            raise RuntimeError(self.stage.GetCompositionErrors())
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.physics = omni.physx.get_physx_simulation_interface()
        self.engine = omni.physx.get_physx_interface()
        self.stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        self.controls = {}
        self.terminals = {}
        self.terminal_axes = {}
        for name in ("Supply", "Board", "Meter", "Adjust", "RecStation"):
            info = interface(name)
            for key, value in info["terminals"].items():
                self.terminals[name,key] = point(self.stage, f"{WORLD}/{name}/" + value["frame"])
                self.terminal_axes[name,key] = np.asarray(value["outward_axis"])
            for control in info.get("joints", []):
                label = control["name"]
                body = f"{WORLD}/{name}/" + control["body_prim"]
                matrix=UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(body))
                q=matrix.ExtractRotationQuat()
                original=Rotation.from_quat([*q.GetImaginary(),q.GetReal()])
                self.controls[label] = {**control, "path": body, "rest": point(self.stage, body),
                                        "rest_rotation": original}
        self.parking = {key:point(self.stage,f"{WORLD}/Parking/{key}_Mouth") for key in LEADS}
        self.leads = {key: f"{WORLD}/{name}/Plug{side}" for key, (name,side,_) in LEADS.items()}
        self.paths = [HAND, *FINGERS, *self.leads.values(),
                      *(v["path"] for v in self.controls.values())]
        self.fixture_paths = [
            WORLD + "/Board/Fixed", WORLD + "/RecStation/Fixed",
            WORLD + "/Supply/Fixed", WORLD + "/Adjust/Fixed", WORLD + "/Meter/Fixed", TABLE,
        ]
        self.arm_links = [ROBOT + "/panda_link" + str(i) for i in range(1,8)]
        report_bodies = [*self.paths, *self.arm_links]
        for path in report_bodies:
            PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        self.physics.attach_stage(self.stage_id)
        self.tick = 0
        self._step()
        self.view = tensors.create_simulation_view("numpy", stage_id=self.stage_id)
        self.robot = self.view.create_articulation_view(ROBOT)
        if self.robot.count == 0:
            self.robot = self.view.create_articulation_view(ROBOT + "/rootJoint")
        if self.robot.count != 1:
            raise RuntimeError("Expected one native Panda articulation")
        self.dofs = tuple(str(x) for x in self.robot.dof_paths[0])
        self.arm = sorted([i for i,n in enumerate(self.dofs) if "/panda_joint" in n], key=lambda i:self.dofs[i][-1])
        self.fingers = sorted([i for i,n in enumerate(self.dofs) if "/panda_finger_joint" in n],
                              key=lambda i:self.dofs[i][-1])
        if len(self.arm) != 7 or len(self.fingers) != 2:
            raise RuntimeError(f"Incorrect Franka Hand or Panda articulation: {self.dofs}")
        self.bodies = {p:self.view.create_rigid_body_view(p) for p in self.paths}
        self.base = self.view.create_rigid_body_view(ROBOT + "/panda_link0").get_transforms()[0].copy()
        self.grip_filters = [*self.leads.values(), *(c["path"] for c in self.controls.values())]
        self.grip_contacts = [self.view.create_rigid_contact_view(p, self.grip_filters) for p in FINGERS]
        self.fixture_contacts = [self.view.create_rigid_contact_view(p, self.fixture_paths)
                                 for p in [HAND, *self.arm_links, *FINGERS]]
        self.indices = np.zeros(1, dtype=np.int32)
        self.target = self.robot.get_dof_position_targets()[0].copy()
        self.target[self.arm] = config["robot"]["home_rad"]
        self.target[self.fingers] = config["robot"]["initial_finger_m"]
        for _ in range(round(config["execution"]["settle_s"] / self.dt)):
            self.step(self.target, np.zeros(len(self.dofs)))
        self.start_tick = self.tick
        self.rack_home = {key:self.pose(path).copy() for key,path in self.leads.items()}

    def _step(self):
        self.physics.simulate(self.dt, self.tick * self.dt)
        self.physics.fetch_results()
        self.tick += 1

    def step(self, targets, velocities):
        self.target = np.asarray(targets, dtype=np.float32).copy()
        self.robot.set_dof_position_targets(self.target[None, :], self.indices)
        self.robot.set_dof_velocity_targets(np.asarray(velocities, dtype=np.float32)[None, :], self.indices)
        self._step()

    @property
    def seconds(self):
        return (self.tick - self.start_tick) * self.dt

    def pose(self, path):
        return self.bodies[path].get_transforms()[0].copy()

    def poses(self):
        return {key:self.pose(path) for key, path in self.leads.items()}

    def reading(self, name):
        meta = self.controls[name]
        pose = self.pose(meta["path"])
        if meta["kind"] == "button":
            axis = "XYZ".index(meta["axis"])
            return float((pose[axis] - meta["rest"][axis]) * meta["axis_direction"])
        orientation=meta["rest_rotation"].inv()*Rotation.from_quat(pose[3:])
        signed = float(orientation.as_euler("xyz", degrees=True)[2])
        if name == "Needle":
            return -signed
        clockwise=(-signed)%360.
        return 0. if clockwise>325. else clockwise


    def contacts(self):
        vectors = [v.get_normal_contact_force_matrix(self.dt)[0] for v in self.grip_contacts]
        return np.linalg.norm(np.stack(vectors), axis=-1)

    def fixture_forces(self):
        return np.linalg.norm(np.stack([v.get_normal_contact_force_matrix(self.dt)[0]
                                        for v in self.fixture_contacts]), axis=-1)

    def prewire_report(self, specs):
        report = {}
        for item in specs:
            measurements=[]
            for side, (name, terminal), connection in zip("AB",item["endpoints"],item["terminations"]):
                path=item["path"]+"/"+side
                mouth=self.terminals[name,terminal]
                outward=self.terminal_axes[name,terminal]
                if connection=="side_clamp":
                    spec=interface(name)["terminals"][terminal]
                    tip=point(self.stage,path+"/ConductorTip")
                    mouth=mouth+np.asarray(spec["side_entry_m"])-np.asarray(spec["mouth_m"])
                    outward=np.asarray(spec["side_entry_axis"])
                    limits=(.004,.0065)
                else:
                    matrix=UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
                    tip=np.array(matrix.Transform(Gf.Vec3d(*PIN)))
                    limits=(.014,.01685)
                residual=mouth-tip
                depth=float(residual@outward)
                radial=float(np.linalg.norm(residual-depth*outward))
                measurements.append({"termination":connection,"depth_m":depth,"radial_m":radial,
                                     "engaged":limits[0]<=depth<=limits[1] and radial<1e-5})
            report[item["path"].rsplit("/",1)[-1]]=measurements
        return report

    def publish(self):
        self.engine.update_transformations(False, True, False, False)

    def close(self):
        self.grip_contacts.clear()
        self.fixture_contacts.clear()
        self.bodies.clear()
        self.robot = self.view = None
        self.physics.detach_stage()

