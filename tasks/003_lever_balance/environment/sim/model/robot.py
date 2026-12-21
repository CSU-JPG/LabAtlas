import numpy as np

HOME = np.array([0.0, -0.40, 0.0, -1.80, 0.0, 1.40, 0.785398])

EFFORT_LIMITS = [87.0] * 4 + [12.0] * 3

def create_view(metadata):
    """Create one control view and resolve indices from complete runtime DOF paths."""
    from isaacsim.core.experimental.prims import Articulation

    view = Articulation(metadata["root"])
    paths = list(view.dof_paths[0])
    indices = {}
    for side in ("left", "right"):
        arm_root = metadata["arms"][side]["root"] + "/"
        arm_indices = [
            i
            for i, path in enumerate(paths)
            if path.startswith(arm_root)
            and path.rsplit("/", 1)[-1] in [f"panda_joint{j}" for j in range(1, 8)]
        ]
        arm_indices.sort(key=lambda i: int(paths[i].rsplit("panda_joint", 1)[-1]))
        finger_indices = [
            i
            for i, path in enumerate(paths)
            if path.startswith(arm_root) and "/panda_finger_joint" in path
        ]
        finger_indices.sort(key=lambda i: paths[i])
        assert len(arm_indices) == 7 and len(finger_indices) == 2, (side, paths)
        indices[side] = {"arm": arm_indices, "fingers": finger_indices}

    assert view.num_dofs == 18 and len(view) == 1, (view.num_dofs, paths)
    metadata["dof_paths"] = paths
    metadata["indices"] = indices
    metadata["link_paths"] = list(view.link_paths[0])
    metadata["link_names"] = list(view.link_names)

    masses = view.get_link_masses().numpy()[0]
    inertias = view.get_link_inertias().numpy()[0]
    metadata["mass_properties"]["computed"] = {
        path: {"mass_kg": float(masses[i]), "inertia_kg_m2": inertias[i].tolist()}
        for i, path in enumerate(metadata["link_paths"])
        if "/LeftArm/" in path or "/RightArm/" in path
    }

    metadata["hand_link_indices"] = {
        side: metadata["link_paths"].index(metadata["arms"][side]["hand"])
        for side in ("left", "right")
    }

    # A fixed-base Jacobian omits root link, so link index i maps to row i-1.
    jacobian = view.get_jacobian_matrices()
    metadata["jacobian_shape"] = list(jacobian.shape)
    assert jacobian.shape[1] == len(metadata["link_paths"]) - 1, jacobian.shape
    metadata["hand_jacobian_indices"] = {
        side: i - 1 for side, i in metadata["hand_link_indices"].items()
    }
    return view

def home_targets(metadata, opening=0.035):
    q = np.zeros((1, 18), dtype=np.float32)
    for side in ("left", "right"):
        q[0, metadata["indices"][side]["arm"]] = HOME
        q[0, metadata["indices"][side]["fingers"]] = opening
    return q

def gravity_compensate(view, metadata):
    """Feed forward only the official articulated gravity compensation forces."""
    efforts = view.get_dof_gravity_compensation_forces().numpy()
    assert efforts.shape == (1, 18), efforts.shape
    for side in ("left", "right"):
        indices = metadata["indices"][side]
        efforts[0, indices["arm"]] = np.clip(
            efforts[0, indices["arm"]], -np.array(EFFORT_LIMITS), EFFORT_LIMITS
        )
        # Bound total actuator output: abs(PD) + abs(gravity feedforward) <= hardware limit.
        available = np.maximum(
            0.0, np.array(EFFORT_LIMITS) - np.abs(efforts[0, indices["arm"]])
        )
        view.set_dof_max_efforts(available[None, :], dof_indices=indices["arm"])
        efforts[0, indices["fingers"]] = 0
    view.set_dof_efforts(efforts)
    return efforts

