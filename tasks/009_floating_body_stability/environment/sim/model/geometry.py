HULL = (0.203, 0.363, 0.080)

TANK = (0.480, 0.700, 0.140)

WALL = 0.006

WATER = 0.080

LOW = 0.100

HIGH = 0.211

HEIGHTS = (LOW, 0.1555, HIGH, 0.2665, 0.322)

TICK = 0.0075

TRACK_HALF_WIDTHS = (0.069, 0.0615, 0.0465, 0.0315, 0.018)

MOUNT_Y = -0.020

def rectangle(x, y, z):
    return [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]

