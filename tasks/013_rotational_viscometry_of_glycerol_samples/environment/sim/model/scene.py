WORLD = "/World"

VISC = f"{WORLD}/Viscometer"

ROBOT = f"{WORLD}/UR5eRobot"

GRIP = f"{ROBOT}/Gripper/Robotiq_2F_85"

LABELS = ("A","B","Rinse")

def cup_path(label):
    return f"{WORLD}/Cup{label}"

