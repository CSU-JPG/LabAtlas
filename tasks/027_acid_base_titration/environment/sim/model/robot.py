import numpy as np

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
        hand_paths = metadata["arms"][side].get("hand_joints")
        if hand_paths is None:
            hand_paths = sorted(path for path in paths
                                if path.startswith(arm_root) and "/panda_finger_joint" in path)
            assert len(hand_paths) == 2, (side, paths)
        else:
            hand_paths = hand_paths.values()
        finger_indices = [paths.index(path) for path in hand_paths]
        assert len(arm_indices) == 7, (side, paths)
        indices[side] = {"arm": arm_indices, "fingers": finger_indices}

    expected_dofs = sum(len(group) for side in indices.values() for group in side.values())
    assert view.num_dofs == expected_dofs and len(view) == 1, (view.num_dofs, paths)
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



def gravity_compensate(view, metadata):
    """Feed forward only the official articulated gravity compensation forces."""
    efforts = view.get_dof_gravity_compensation_forces().numpy()
    assert efforts.shape == (1, view.num_dofs), efforts.shape
    arm_indices = [index for side in ("left", "right")
                   for index in metadata["indices"][side]["arm"]]
    driven_indices = arm_indices.copy()
    limits = list(EFFORT_LIMITS) * 2
    for side in ("left", "right"):
        fingers = metadata["indices"][side]["fingers"]
        if "hand_joints" in metadata["arms"][side]:
            driven_indices.extend(fingers)
            limits.extend([0.35] * len(fingers))
        else:
            efforts[0, fingers] = 0
    limits = np.asarray(limits)
    gravity = np.clip(efforts[0, driven_indices], -limits, limits)
    efforts[0, driven_indices] = gravity
    # Bound total actuator output: abs(PD) + abs(gravity feedforward) <= hardware limit.
    view.set_dof_max_efforts((limits - np.abs(gravity))[None, :], dof_indices=driven_indices)
    view.set_dof_efforts(efforts)
    return efforts

