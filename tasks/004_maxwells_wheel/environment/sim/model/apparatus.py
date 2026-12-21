"""Contact-operated Maxwell apparatus and tension-only wound-cord dynamics."""
import math
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics

ROOT = "/World/Experiment/MaxwellWheel"
BODIES = ("Wheel", "Pin", "Upper", "Lower")
G = 9.81


def dimensions(asset_dir):
    return yaml.safe_load((asset_dir / "spec.yaml").read_text())


class Apparatus:
    def __init__(self, stage, config, task_dir, *, render=False):
        from isaacsim.core.experimental.prims import RigidPrim
        import omni.physx

        self.dt = 1 / config["physics"]["hz"]
        self.params = config["apparatus"]
        spec = dimensions(task_dir)
        self.dim = spec["setup"]
        self.meta = spec["manufacturer"]
        self.origin = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(
            stage.GetPrimAtPath(ROOT)).ExtractTranslation())
        self.paths = [f"{ROOT}/{name}" for name in BODIES]
        self.view = RigidPrim(self.paths)
        self.contacts = []
        self.decoded = {}
        self._reports = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.contact)
        self.radius = self.meta["spindle_radius_in_p2131880"]
        self.rounding = self.params["bottom_turn_rad"]
        d = (self.dim["wheel_start"]-self.dim["wheel_unwound"])/self.radius
        self.angle = math.sqrt(d*(d+2*self.rounding))
        self.initial_winding_angle = self.angle
        self.last_rotation = None
        self.anchors = [self.origin+np.array([s*self.dim["anchor_x"], -self.radius, self.dim["anchor_z"]])
                        for s in (-1,1)]
        self.cord_length = self.dim["anchor_z"] - self.dim["wheel_unwound"]
        self.tension = [0.,0.]
        self.render_lines = []
        # The frozen initial scene shows the wound cords. Live rendering uses the
        # same integrated rigid-body state as the tension model and the judge.
        stage.OverridePrim(f"{ROOT}/Cords").SetActive(False)
        if render:
            self.set_up_line_visuals(stage)
        self.read()

    def read(self):
        from scipy.spatial.transform import Rotation

        positions, rotations = self.view.get_world_poses()
        self.positions = positions.numpy().astype(float)
        self.rotations = Rotation.from_quat(np.roll(rotations.numpy(), -1, axis=1))
        self.velocity, self.omega = (v.numpy().astype(float) for v in self.view.get_velocities())
        rotation = self.rotations[0]
        if self.last_rotation is not None:
            self.angle += (self.last_rotation.inv() * rotation).as_rotvec()[0]
        self.last_rotation = rotation

    def contact(self, headers, data):
        for event in headers:
            if not event.num_contact_data:
                continue
            names = []
            for key in (event.actor0,event.actor1,event.collider0,event.collider1):
                if key not in self.decoded:
                    self.decoded[key] = str(PhysicsSchemaTools.intToSdfPath(key))
                names.append(self.decoded[key])
            if not any(p.startswith(ROOT+"/") for p in names):
                continue
            force = 0.
            for j in range(event.contact_data_offset, event.contact_data_offset+event.num_contact_data):
                sample = data[j]
                force += abs(np.dot(sample.impulse, sample.normal)) / self.dt
            if force >= .025:
                self.contacts.append((names, force))

    def force(self, a, b):
        return sum(f for pair,f in self.contacts if any(a in p for p in pair) and any(b in p for p in pair))

    def advance_forces(self):
        # Energy gradient of each stretched cord. Positive winding pays out on descent,
        # then tension winds the opposite side as the axle passes the last turn.
        center = self.positions[0]
        axis = self.rotations[0].apply([1.,0.,0.])
        velocity, omega = self.velocity[0], self.omega[0]
        speed = float(omega @ axis)
        arc = math.hypot(self.angle, self.rounding)
        wound = self.radius*(arc-self.rounding)
        slope = self.radius*self.angle/arc
        torque = -axis*(self.params["axle_drag_nm"]*math.tanh(speed/2) +
                        self.params["air_drag_per_rad_s"]*speed)
        lengths, jacobians = [], []
        for i,sign in enumerate((-1,1)):
            arm = sign*self.dim["anchor_x"]*axis
            delta = self.anchors[i]-center-arm
            length = np.linalg.norm(delta)
            direction = delta/length
            lengths.append(length+wound-self.cord_length)
            jacobians.append(np.r_[-direction,slope*axis-np.cross(arm,direction)])
        # Backward-Euler spring/damper response for two coupled cords. Updating
        # the force from the pre-step body state keeps transverse modes stable.
        j=np.asarray(jacobians)
        basis=self.rotations[0].as_matrix()
        inv_i=(basis / [self.meta["axial_inertia"],.00062,.00062]) @ basis.T
        influence=j[:,:3] @ j[:,:3].T / self.meta["wheel_mass"] + j[:,3:] @ inv_i @ j[:,3:].T
        rates=j @ np.r_[velocity,omega] + self.dt*(j @ np.r_[[0,0,-G],inv_i@torque])
        k=self.params["cord_stiffness_n_m"]
        b=self.params["cord_damping_ns_m"]+k*self.dt
        rhs=k*np.asarray(lengths)+b*rates
        coupling=np.eye(2)+self.dt*b*influence
        # Unilateral spring: slack rope can pull zero newtons, never push.
        loads=np.linalg.solve(coupling,rhs)
        if np.any(loads < 0):
            idx=int(np.argmax(loads))
            loads[:]=0
            loads[idx]=max(0.,rhs[idx]/coupling[idx,idx])
        self.tension=loads.tolist()
        wrench=-(loads @ j)
        total=wrench[:3]
        torque+=wrench[3:]
        # A taut wound cord resists transverse sliding across the axle.
        # The response dissipates nutation without braking spin about the axle.
        for i,sign in enumerate((-1,1)):
            if loads[i] <= 0:
                continue
            arm=sign*self.dim["anchor_x"]*axis
            transverse=np.cross(omega,arm)
            drag=-self.params["cord_side_damping_ns_m"]*transverse
            torque+=np.cross(arm,drag)
        # The preloaded cursor guides balance 0.18 N at rest. Viscous guide resistance
        # is authored on each slider; there is no target-position drive on a cursor.
        forces = np.array([total,[0,0,0],[0,0,.018*G],[0,0,.018*G]])
        self.view.apply_forces_and_torques_at_pos(forces=forces, torques=[torque,[0,0,0],[0,0,0],[0,0,0]])
        self.contacts.clear()

    def set_up_line_visuals(self, stage):
        from pxr import UsdShade
        parent = stage.DefinePrim(f"{ROOT}/LiveCords", "Xform")
        shader = UsdShade.Material.Get(stage, f"{ROOT}/_materials/Blue_braided_cord")
        for name in ("Left","Right"):
            curves = UsdGeom.BasisCurves.Define(stage, f"{parent.GetPath()}/{name}")
            curves.CreateTypeAttr("linear")
            curves.CreateWidthsAttr([2*self.dim["cord_visual_radius"]])
            curves.SetWidthsInterpolation("constant")
            GfColor = Gf.Vec3f(.028,.125,.27)
            curves.CreateDisplayColorAttr([GfColor])
            if shader:
                UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(shader)
            self.render_lines.append(curves)

    def draw_lines(self):
        from scipy.spatial.transform import Rotation

        axis = self.rotations[0].apply([1., 0., 0.])
        center = self.positions[0]
        direction = math.tanh(self.angle / self.rounding)
        turns = abs(self.angle) / (2 * math.pi)
        count = math.ceil(16 * turns) + 1
        radial = np.array([0., -direction, math.sqrt(max(0., 1 - direction**2))])
        radial -= (radial @ axis) * axis
        if np.linalg.norm(radial) < 1e-9:
            radial = np.eye(3)[np.argmin(np.abs(axis))]
            radial -= (radial @ axis) * axis
        radial *= self.radius / np.linalg.norm(radial)
        winding_span = .042 * min(1., abs(self.angle) / self.initial_winding_angle)
        wrap = np.linspace(0., self.angle, count)
        wound_points = Rotation.from_rotvec(wrap[:, None] * axis).apply(radial)
        for idx, sign in enumerate((-1, 1)):
            at = center + sign * self.dim["anchor_x"] * axis
            lead = sign * axis * np.linspace(0., -winding_span, count)[:, None]
            points = at + lead + wound_points
            curves = self.render_lines[idx]
            curves.CreateCurveVertexCountsAttr().Set([count + 1])
            curves.CreatePointsAttr().Set([
                Gf.Vec3f(*point) for point in np.vstack((self.anchors[idx], points)) - self.origin
            ])

    def close(self):
        self._reports = None

