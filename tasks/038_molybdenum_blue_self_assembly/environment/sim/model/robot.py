import numpy as np

EFFORT_LIMITS = [87.0] * 4 + [12.0] * 3

def create_view(metadata):
    from isaacsim.core.experimental.prims import Articulation
    view = Articulation(metadata["root"])
    paths = list(view.dof_paths[0])
    indices = {}
    for side in ("left", "right"):
        arm_root = metadata["arms"][side]["root"] + "/"
        arm_indices = [
            i for i, path in enumerate(paths)
            if path.startswith(arm_root) and path.rsplit("/", 1)[-1] in [f"panda_joint{j}" for j in range(1, 8)]
        ]
        arm_indices.sort(key=lambda i: int(paths[i].rsplit("panda_joint", 1)[-1]))
        finger_indices = [
            i for i, path in enumerate(paths)
            if path.startswith(arm_root) and "/panda_finger_joint" in path
        ]
        finger_indices.sort(key=lambda i: paths[i])
        assert len(arm_indices) == 7 and len(finger_indices) == 2, (side, paths)
        indices[side] = {"arm": arm_indices, "fingers": finger_indices}
    assert view.num_dofs == 18 and len(view) == 1, (view.num_dofs, paths)
    return view, indices

def gravity_compensate(view, metadata):
    """Feed forward only the official articulated gravity compensation forces."""
    efforts = view.get_dof_gravity_compensation_forces().numpy()
    assert efforts.shape == (1, 18), efforts.shape
    for side in ("left", "right"):
        indices = metadata["indices"][side]
        efforts[0, indices["arm"]] = np.clip(
            efforts[0, indices["arm"]], -np.array(EFFORT_LIMITS), EFFORT_LIMITS
        )
        available = np.maximum(
            0.0, np.array(EFFORT_LIMITS) - np.abs(efforts[0, indices["arm"]])
        )
        view.set_dof_max_efforts(available[None, :], dof_indices=indices["arm"])
        efforts[0, indices["fingers"]] = 0
    view.set_dof_efforts(efforts)
    return efforts
