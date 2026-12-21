import numpy as np
from scipy.spatial.transform import Rotation

ARM='/World/Piper'
BASE = "Geometry/base_link"

WRIST = BASE + "/link1/link2/link3/link4/link5/link6"

JOINT_NAMES = tuple(f"joint{n}" for n in range(1, 9))

HOME = (0.0, 1.57, -1.3485, 0.0, 0.0, 0.0)

MAX_GAP_M = 0.070

TCP_OFFSET_M = np.array([0.0, 0.0, 0.12003])

def _rotation(quaternion):
    """Convert a Gf quaternion to a SciPy rotation."""
    return Rotation.from_quat([*quaternion.GetImaginary(), quaternion.GetReal()])

def _joints(stage, robot_path):
    from pxr import Usd, UsdPhysics

    base = stage.GetPrimAtPath(f"{robot_path}/{BASE}")
    if not base or not base.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError(f"{robot_path} does not compose the PiPER articulation")
    joints = {
        prim.GetName(): UsdPhysics.Joint(prim)
        for prim in Usd.PrimRange(base)
        if prim.IsA(UsdPhysics.Joint)
    }
    if any(name not in joints for name in JOINT_NAMES):
        raise RuntimeError(f"Missing PiPER joints under {base.GetPath()}: {list(joints)}")
    return base, joints


class PiperControl:
    def __init__(self, stage, robot_path):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import UsdPhysics

        base, joints = _joints(stage, robot_path)
        self.view = Articulation(str(base.GetPath()))
        self.wrist = RigidPrim(f"{robot_path}/{WRIST}")
        actual_dofs = [str(path).rsplit("/", 1)[-1] for path in self.view.dof_paths[0]]
        if sorted(actual_dofs) != sorted(JOINT_NAMES):
            raise RuntimeError(f"Unexpected PiPER runtime DOFs: {actual_dofs}")
        self.arm = [actual_dofs.index(name) for name in JOINT_NAMES[:6]]
        self.fingers = [actual_dofs.index(name) for name in JOINT_NAMES[6:]]
        self.effort_limits = np.array([
            UsdPhysics.DriveAPI(joints[name].GetPrim(), UsdPhysics.Tokens.angular)
            .GetMaxForceAttr().Get() for name in JOINT_NAMES[:6]
        ])

    def initialize(self, arm_positions=HOME, gap_m=MAX_GAP_M):
        """Set the initial physical state once before executing a task."""
        half_gap = self._half_gap(gap_m)
        self.view.set_dof_positions([*arm_positions, half_gap, -half_gap],
                                    dof_indices=self.arm + self.fingers)
        self.view.set_dof_velocities(0.0)
        self.command(arm_positions, gap_m)

    @staticmethod
    def _half_gap(gap_m):
        if not 0.0 <= gap_m <= MAX_GAP_M:
            raise ValueError(f"PiPER jaw gap {gap_m} is outside [0, {MAX_GAP_M}] m")
        return gap_m / 2

    def command(self, arm_positions, gap_m):
        """Drive the arm and actuator jaw. Joint8 follows the authored coupling."""
        forces = self.view.get_dof_gravity_compensation_forces().numpy()
        num_dofs = self.view.num_dofs
        if forces.shape not in ((1, num_dofs), (1, num_dofs + 6)):
            raise RuntimeError(f"Unexpected PiPER gravity compensation tensor: {forces.shape}")
        # PhysX can prepend a six-column base wrench even for a world-anchored USD asset.
        joint_forces = forces[0, -num_dofs:]
        arm_forces = np.clip(joint_forces[self.arm], -self.effort_limits, self.effort_limits)
        self.view.set_dof_max_efforts(self.effort_limits - np.abs(arm_forces), dof_indices=self.arm)
        self.view.set_dof_efforts(arm_forces, dof_indices=self.arm)
        self.view.set_dof_position_targets(arm_positions, dof_indices=self.arm)
        self.view.set_dof_position_targets([self._half_gap(gap_m)], dof_indices=self.fingers[:1])

    def tcp_pose(self):
        """Read the physics wrist pose, then apply the fixed tool offset."""
        pos, quaternion = self.wrist.get_world_poses()
        orientation = Rotation.from_quat(np.roll(quaternion.numpy()[0], -1))
        return pos.numpy()[0] + orientation.apply(TCP_OFFSET_M), orientation


class PiperKinematics:
    def __init__(self, stage, robot_path):
        from pxr import UsdGeom, UsdPhysics

        base, joints = _joints(stage, robot_path)
        base_world = UsdGeom.XformCache().GetLocalToWorldTransform(base)
        self.base_position = np.array(base_world.ExtractTranslation())
        self.base_orientation = _rotation(base_world.ExtractRotationQuat())
        frames, bounds = [], []
        parent_path = base.GetPath()
        for name in JOINT_NAMES[:6]:
            joint = UsdPhysics.RevoluteJoint(joints[name].GetPrim())
            if not joint or joint.GetBody0Rel().GetTargets() != [parent_path]:
                raise RuntimeError(f"Unexpected arm chain at {name}")
            child_path, = joint.GetBody1Rel().GetTargets()
            parent_path = child_path
            axis = str(joint.GetAxisAttr().Get())
            axes = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
            frames.append((
                np.array(joint.GetLocalPos0Attr().Get()),
                _rotation(joint.GetLocalRot0Attr().Get()),
                np.array(joint.GetLocalPos1Attr().Get()),
                _rotation(joint.GetLocalRot1Attr().Get()).inv(),
                np.array(axes[axis]),
            ))
            bounds.append([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
        if str(parent_path) != f"{robot_path}/{WRIST}":
            raise RuntimeError(f"Unexpected PiPER wrist: {parent_path}")
        self.frames = frames
        self.lower, self.upper = np.deg2rad(bounds).T

    def _forward(self, arm_positions):
        """Return the world TCP position and rotation from the arm coordinates."""
        position, orientation = self.base_position.copy(), self.base_orientation
        for angle, (parent_offset, parent_rot, child_offset, child_inverse, axis) in zip(
            np.asarray(arm_positions, dtype=float).reshape(6), self.frames
        ):
            position += orientation.apply(parent_offset)
            orientation = orientation * parent_rot * Rotation.from_rotvec(axis * angle) * child_inverse
            position -= orientation.apply(child_offset)
        return position + orientation.apply(TCP_OFFSET_M), orientation

    def forward(self,q):
        position,orientation=self._forward(q)
        frame=np.eye(4)
        frame[:3,:3]=orientation.as_matrix()
        frame[:3,3]=position
        return frame
