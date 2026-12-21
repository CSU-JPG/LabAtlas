import json
from pathlib import Path

import numpy as np
from pxr import UsdGeom

WORLD = "/World"

ROBOT = WORLD + "/Panda"

HAND = ROBOT + "/panda_hand"

TABLE = WORLD + "/ContactSurfaces/Support_019_Worksurface_Auxiliary"

LEADS = {
    "RedA": ("Red", "A", "P1"), "RedB": ("Red", "B", "P2"),
    "BlackA": ("Black", "A", "Q1"), "BlackB": ("Black", "B", "Q2"),
}

PIN = np.array([0., 0., .04394])

AXIS = np.array([0., 0., 1.])

GRIP = np.array([0., 0., .0137])

PARK_DEPTH = (.0149, .01695)

def point(stage, path):
    cache = UsdGeom.XformCache()
    return np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation())

_INTERFACES = json.loads(Path(__file__).with_name("interfaces.json").read_text())


def interface(name):
    return _INTERFACES[name]
