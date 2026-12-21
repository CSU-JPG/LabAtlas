from .scene import DIRECTORY
import json

CONFIGURATION = json.loads((DIRECTORY / "initial_scene.json").read_text())["configuration"]
TASK = CONFIGURATION["task"]
TASK_ORIGIN = CONFIGURATION["task_origin_m"]
