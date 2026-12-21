from pathlib import Path
import numpy as np
from pxr import UsdGeom

FRAME = Path(__file__).parent
FRAME_PATH = "/World/Stand"
TRAY_PATH = "/World/Tray"
FILL_PATH = "/World/SourceBeaker"
CATCH_PATH = "/World/ReceiverBeaker"
ROBOT_PATH = "/World/Robot"
PHYSICS = "/World/Physics"
VALVE_PATH = FRAME_PATH + "/Visuals/ValveRotor"
ARM_ROOT = ROBOT_PATH + "/base_link/arm_base"
HANDS = {side: ROBOT_PATH + "/" + scope for side,scope in [("left","LeftHand"),("right","Hand")]}

def xyz_translate(prim):
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation())


