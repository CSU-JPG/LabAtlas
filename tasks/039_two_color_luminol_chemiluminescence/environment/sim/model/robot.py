"""Frozen robot and palm prim paths."""

ROBOT = "/World/Robot"

ARMS = {side: ROBOT + "/" + side.capitalize() + "Arm" for side in ("left", "right")}

HANDS = {side: ARMS[side] + "/Hand" for side in ARMS}

PALMS = {side: f"{path}/{side[0]}_mount" for side,path in HANDS.items()}
