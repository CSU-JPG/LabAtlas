DROPPER = "/World/KSCN"

PIPE = DROPPER + "/Pipette"

BULBS = [DROPPER + "/BulbLeft", DROPPER + "/BulbRight"]

SAMPLES = ("FeCl3", "FeCl2")

TUBE = {name: "/World/" + name + "_Tube" for name in SAMPLES}

CUP = {name: "/World/" + name + "_Cup" for name in SAMPLES}

