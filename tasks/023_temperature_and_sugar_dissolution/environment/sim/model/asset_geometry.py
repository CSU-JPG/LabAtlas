"""Dimensions of the three equipment assets, in meters."""

BATH = "water_bath_thermo_precision_gp15d"
SCOOP = "weighing_scoop_belart_f36747_0000"
TIMER = "timer_traceable_5004"
GROUPS = ("cold", "warm")
BATH_TOP = .233
BATH_FLOOR = .083
BATH_WATER = .197
BATH_SURFACE_BANDS = 38
WELL_DEPTH = (.300, .330)
WELL_WIDTH = (.154, .301)
WELL_CENTER = (.168, -.101)
WELL_Y = .014
RACK_TOP = .166
RACK_Y = WELL_Y
RACK_X = WELL_CENTER
BEAKER_FOOT_RADIUS = .0149
SCOOP_LIP = (0., .041, .0055)
SCOOP_GRIP = (0., -.037, .012)
TIMER_SECONDS = (-.0022, -.022, .0158)
TIMER_START = (.024, -.022, .0168)
TIMER_TRAVEL = .0014
TIMER_TRIP = .0008
TIMER_RELEASE = .00035

# Center and size. The two cavities remain open.
BATH_CASE = [
    ("Lower_enclosure", (0, 0, .0455), (.587, .392, .075)),
    ("Front_housing", (0, -.174, .157), (.587, .044, .148)),
    ("Rear_housing", (0, .188, .157), (.587, .016, .148)),
    ("Left_housing", (-.274, .014, .157), (.039, .332, .148)),
    ("Right_housing", (.269, .014, .157), (.049, .332, .148)),
    ("Divider_housing", (.073, .008, .157), (.035, .321, .148)),
]
SCOOP_SHAPES = [
    ("Bowl_floor", (0, .014, .0015), (.030, .054, .003)),
    ("Bowl_back", (0, -.0132, .006), (.031, .0016, .010)),
    ("Bowl_left", (-.0152, .015, .0055), (.0016, .053, .010)),
    ("Bowl_right", (.0152, .015, .0055), (.0016, .053, .010)),
    ("Handle", (0, -.037, .012), (.013, .032, .006)),
    ("Handle_neck", (0, -.021, .010), (.014, .008, .010)),
]
TIMER_SHAPES = [("Housing", (0, 0, .00635), (.070, .064, .0127))]

