from pathlib import Path
import numpy as np
from pxr import UsdGeom

HOME = np.array([0.0, -0.40, 0.0, -1.80, 0.0, 1.40, 0.785398])

EFFORT_LIMITS = [87.0] * 4 + [12.0] * 3

TCP_OFFSET=np.array([0.,0.,.1034])

def _quaternion(matrix):
    q = matrix.ExtractRotationQuat()
    return np.array([q.GetReal(), *q.GetImaginary()], dtype=float)

def create_view(metadata):
    """Create one control view and resolve indices from complete runtime DOF paths."""
    from isaacsim.core.experimental.prims import Articulation
    view = Articulation(metadata["root"])
    paths = list(view.dof_paths[0])
    indices = {}
    for side in ("left", "right"):
        arm_root = metadata["arms"][side]["root"] + "/"
        arm_indices = [i for i, path in enumerate(paths)
                       if path.startswith(arm_root) and path.rsplit("/", 1)[-1] in
                       [f"panda_joint{j}" for j in range(1, 8)]]
        arm_indices.sort(key=lambda i: int(paths[i].rsplit("panda_joint", 1)[-1]))
        finger_indices = [i for i, path in enumerate(paths)
                          if path.startswith(arm_root) and "/panda_finger_joint" in path]
        finger_indices.sort(key=lambda i: paths[i])
        assert len(arm_indices) == 7 and len(finger_indices) == 2, (side, paths)
        indices[side] = {"arm": arm_indices, "fingers": finger_indices,"arm_paths":[paths[i] for i in arm_indices],"finger_paths":[paths[i] for i in finger_indices]}
    assert view.num_dofs == 18 and len(view) == 1, (view.num_dofs, paths)
    metadata["dof_paths"] = paths
    metadata["indices"] = indices
    metadata["link_paths"] = list(view.link_paths[0])
    metadata["link_names"] = list(view.link_names)
    masses = view.get_link_masses().numpy()[0]
    inertias = view.get_link_inertias().numpy()[0]
    metadata["mass_properties"]["computed"] = {
        path: {"mass_kg": float(masses[i]), "inertia_kg_m2": inertias[i].tolist()}
        for i, path in enumerate(metadata["link_paths"]) if "/LeftArm/" in path or "/RightArm/" in path}
    metadata["hand_link_indices"] = {side: metadata["link_paths"].index(metadata["arms"][side]["hand"])
                                     for side in ("left", "right")}
    # A fixed-base Jacobian omits root link, so link index i maps to row i-1.
    jacobian = view.get_jacobian_matrices()
    metadata["jacobian_shape"] = list(jacobian.shape)
    assert jacobian.shape[1] == len(metadata["link_paths"]) - 1, jacobian.shape
    metadata["hand_jacobian_indices"] = {side: i - 1 for side, i in metadata["hand_link_indices"].items()}
    return view

def home_targets(metadata, opening=0.040):
    q = np.zeros((1, 18), dtype=np.float32)
    for side in ("left", "right"):
        q[0, metadata["indices"][side]["arm"]] = metadata.get("home_by_side",{}).get(side,HOME)
        q[0, metadata["indices"][side]["fingers"]] = opening
    return q

def gravity_compensate(view, metadata, gripper_efforts_N=None):
    """Apply arm gravity compensation and optional signed active-finger commands.

    Finger feedforward is zero by default. Runtime.set_gripper_effort reserves
    its magnitude from the unchanged 30 N actuator budget; the mimic follower
    remains passive. Negative finger effort closes the parallel gripper.
    """
    efforts = view.get_dof_gravity_compensation_forces().numpy()
    assert efforts.shape == (1, 18), efforts.shape
    for side in ("left", "right"):
        indices = metadata["indices"][side]
        efforts[0, indices["arm"]] = np.clip(efforts[0, indices["arm"]], -np.array(EFFORT_LIMITS), EFFORT_LIMITS)
        # Bound total actuator output: abs(PD) + abs(gravity feedforward) <= hardware limit.
        available = np.maximum(0.0, np.array(EFFORT_LIMITS) - np.abs(efforts[0, indices["arm"]]))
        view.set_dof_max_efforts(available[None, :], dof_indices=indices["arm"])
        efforts[0, indices["fingers"]] = 0
        if gripper_efforts_N is not None:
            command = float(gripper_efforts_N.get(side, 0.0))
            if not np.isfinite(command) or abs(command) > 30.0:
                raise ValueError("Signed gripper effort must be within 30 N")
            active = next(i for i, path in zip(indices["fingers"], indices["finger_paths"])
                          if path.rsplit("/", 1)[-1] == "panda_finger_joint1")
            efforts[0, active] = command
    view.set_dof_efforts(efforts)
    return efforts

class Kinematics:
 """Official Lula Franka solver. IK tests do not move any scene object."""
 def __init__(self,stage,metadata,side):
  import omni.kit.app,lula
  omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.motion_generation",True)
  from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
  model=Path(__file__).resolve().parents[1] / "kinematics"
  self.solver=LulaKinematicsSolver(robot_description_path=str(model/"robot_descriptor.yaml"),urdf_path=str(model/"lula_franka_gen.urdf"));self.solver.max_num_descents=32;self.solver.ccd_max_iterations=80;self.solver.bfgs_max_iterations=150;self.solver.sampling_seed=1729;self.solver.bfgs_cspace_limit_biasing=lula.CyclicCoordDescentIkConfig.CSpaceLimitBiasing.ENABLE
  matrix=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(metadata["arms"][side]["base"]));self.solver.set_robot_base_pose(np.asarray(matrix.ExtractTranslation()),_quaternion(matrix));self.lower,self.upper=self.solver.get_cspace_position_limits();self.metadata=metadata
 def forward(self,q):return self.solver.compute_forward_kinematics("panda_hand",np.asarray(q,dtype=float))
 def solve(self,position,orientation,warm_start=None):
  warm=HOME if warm_start is None else np.asarray(warm_start,dtype=float);seeds=[warm,HOME,[0,-.8,-.8,-1.9,-1.4,1.7,.5],[0,-.8,.8,-1.9,1.4,1.7,.5]];candidates=[]
  for i,seed in enumerate(seeds):
   self.solver.sampling_seed=1729+i;q,ok=self.solver.compute_inverse_kinematics("panda_hand",np.asarray(position,dtype=float),np.asarray(orientation,dtype=float),warm_start=np.clip(seed,self.lower+1e-4,self.upper-1e-4),position_tolerance=.00005,orientation_tolerance=.0005);q=np.asarray(q)
   if not ok or q.shape!=(7,) or np.any(q<self.lower) or np.any(q>self.upper):continue
   p,r=self.forward(q);error=float(np.linalg.norm(np.asarray(p).ravel()-position))
   if error<.0002:candidates.append((float(np.linalg.norm(q-warm)),q,error))
  if not candidates:return warm.copy(),False
  _,q,error=min(candidates,key=lambda x:x[0]);return q,True
