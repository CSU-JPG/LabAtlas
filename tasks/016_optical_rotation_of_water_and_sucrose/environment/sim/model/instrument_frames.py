import math

BODY = "/World/Polarimeter"
LID = BODY + "/Lid"
CELLS = {name: "/World/" + name for name in ("Water", "Sucrose")}
RACKS = {name: "/World/" + name + "Saddle" for name in CELLS}
HINGE = (-.073, -.139, .174)
CELL_SEAT = (-.075, -.050, .152)
CELL_COLLAR_RADIUS = .0165
CELL_COLLAR_OFFSETS_X = (-.051,.051)
CHAMBER_SADDLE_SIZE = (.012,.020,.006)
CHAMBER_SADDLE_INCLINE_DEG = 28.
_chamber_slope=math.radians(CHAMBER_SADDLE_INCLINE_DEG)
_chamber_y=.011
_chamber_z=(CELL_SEAT[2]-(CELL_COLLAR_RADIUS+CHAMBER_SADDLE_SIZE[2]/2)/math.cos(_chamber_slope)
            +_chamber_y*math.tan(_chamber_slope))
CHAMBER_SADDLES = tuple(
    ((CELL_SEAT[0]+x,CELL_SEAT[1]+sign*_chamber_y,_chamber_z),sign*CHAMBER_SADDLE_INCLINE_DEG)
    for x in CELL_COLLAR_OFFSETS_X for sign in (-1,1)
)
RACK_SEAT = (0., 0., .043)
OPEN_DEG = 145.
SCREEN_ANGLE = math.atan2(.115, .200)
SCREEN_NORMAL = (0., -math.sin(SCREEN_ANGLE), math.cos(SCREEN_ANGLE))
SCREEN_INPUTS = {"Zero": (.2536, -.08075, .195+.06325*.575),
                 "Start": (.2536, -.02275, .195+.12125*.575)}

