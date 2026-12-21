from collections import Counter, defaultdict, deque

import numpy as np

def _restore(view, state, controls=True):
    paths = list(view.dof_paths[0])
    if Counter(paths) != Counter(state["paths"]):
        raise ValueError("Frozen articulation DOF paths changed")
    occurrences = defaultdict(deque)
    for index, path in enumerate(state["paths"]):
        occurrences[path].append(index)
    # A native spherical joint has three DOFs sharing one USD joint path.
    # Preserve their native axis order instead of copying its first axis thrice.
    order = [occurrences[path].popleft() for path in paths]
    def values(key):
        return np.asarray(state[key], dtype=np.float32)[:, order]
    view.set_dof_positions(values("q"))
    view.set_dof_velocities(values("v"))
    if controls:
        k, d = [np.asarray(a, dtype=np.float32)[:, order] for a in state["gains"]]
        view.set_dof_gains(k, d)
        view.set_dof_max_efforts(values("max_efforts"))
        view.set_dof_position_targets(values("target"))
        view.set_dof_velocity_targets(values("velocity_target"))
