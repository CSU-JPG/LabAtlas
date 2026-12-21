import numpy as np

from .ik import ARM_JOINTS

HOME = np.array([0.,-1.8,2.1,-1.9,-np.pi/2,0.])
EFFORT_LIMITS = np.array([150.,150.,150.,28.,28.,28.])

def grip_angle(half_width_m):
    # Parallel-grip linkage travel is nearly linear over the working stroke.
    # Command beyond the scoop width so the drive takes up contact.
    return float(np.clip((.0425-half_width_m)*.817/.0425, 0, .817))

def create_view(metadata):
    from isaacsim.core.experimental.prims import Articulation
    view = Articulation(metadata["root"])
    paths = list(view.dof_paths[0])
    joints = {path.rsplit("/",1)[-1]:i for i,path in enumerate(paths)}
    metadata["indices"] = {"right": {"arm":[joints[n] for n in ARM_JOINTS],
                                     "fingers":[joints["finger_joint"]]}}
    metadata["dof_count"] = view.num_dofs
    metadata["dof_paths"] = paths
    return view

def home_targets(metadata, opening=.0425):
    result = np.zeros((1,metadata["dof_count"]), dtype=np.float32)
    result[0,metadata["indices"]["right"]["arm"]] = HOME
    result[0,metadata["indices"]["right"]["fingers"]] = grip_angle(opening)
    return result

def gravity_compensate(view, metadata):
    ids = metadata["indices"]["right"]["arm"]
    compensation = view.get_dof_gravity_compensation_forces().numpy()
    effort=np.zeros_like(compensation)
    effort[0,ids] = np.clip(compensation[0,ids],-EFFORT_LIMITS,EFFORT_LIMITS)
    view.set_dof_max_efforts((EFFORT_LIMITS-np.abs(effort[0,ids]))[None,:],dof_indices=ids)
    view.set_dof_efforts(effort)
