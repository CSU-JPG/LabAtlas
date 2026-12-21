import numpy as np

ROOT = "/World/Robot"
ARMS = {side: ROOT + "/" + side + "Arm" for side in ("Left","Right")}
PALMS = {side: path + "/Hand/Geometry/palm_lower" + ("_left" if side == "Left" else "")
         for side,path in ARMS.items()}
PHYSICS = "/World/PhysicsScene"
HOME = np.array([0., -.76, 0., -2.24, 0., 1.46, .65] + [0.]*16)
