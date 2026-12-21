from pxr import Gf

MIXER = "/World/JLT6"
STATIONS = tuple(f"Station_{i:02d}" for i in range(1,7))
CONTROLS = ("Set","SpeedDown","SpeedUp","TimeDown","TimeUp","LampSwitch","MainSwitch")
PITCH = .139
AXIS_Y = -.036
FLOOR = .019
PARK = .071
JAR_RADIUS = .0496
JAR_FLOOR = .0043
JAR_RIM = .145
NORMAL = Gf.Vec3d(0, 1, -.299).GetNormalized()
