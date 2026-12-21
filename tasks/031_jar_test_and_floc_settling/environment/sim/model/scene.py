DOSES = ["/World/AlumDose", "/World/WaterDose"]
JARS = ["/World/TestJar", "/World/ControlJar"]
PHYSICS = "/World/PhysicsScene"
def dose_sources(process):
    return DOSES[:1] if process.get("control_preloaded",False) else DOSES


