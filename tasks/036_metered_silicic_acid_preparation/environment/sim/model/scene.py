RACK = "/World/TestTubeRack"

TUBE = "/World/Tube"

CUPS = {n:"/World/"+n.capitalize()+"Cup" for n in ("silicate","water","mixture")}

CYLINDERS = {n+"_cylinder":"/World/"+n.capitalize()+"Cylinder"
             for n in ("silicate","water","sample")}

CONTAINERS = CUPS | CYLINDERS

DROPPERS = {
    "indicator":"/World/IndicatorDropper", "acid":"/World/AcidDropper",
    "silicate_trim":"/World/SilicateTrimDropper", "water_trim":"/World/WaterTrimDropper",
}

def pipette(name):
    return DROPPERS[name]+"/Pipette"

def bulbs(name):
    return tuple(DROPPERS[name]+"/Bulb"+side for side in ("Left","Right"))

