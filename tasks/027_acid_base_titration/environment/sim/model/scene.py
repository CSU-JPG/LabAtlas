from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1] / "scene"
STAGE = DIRECTORY / "initial_scene.usdc"
BASE = "/World/Experiment"
DT = 1 / 240


def world(point):
    from .configuration import TASK_ORIGIN
    return np.asarray(point, float) + TASK_ORIGIN
