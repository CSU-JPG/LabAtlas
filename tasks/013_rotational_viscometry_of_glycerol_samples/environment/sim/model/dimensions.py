"""DVE and beaker datums in metres. The X/Y origin is the spindle axis."""
import math

HEAD_HIGH = 0.318
HEAD_LOW_LIMIT = 0.196
HEAD_HIGH_LIMIT = 0.326
COLUMN_Y = 0.148
COLUMN_R = 0.010
COLUMN_LENGTH = 0.3556
COLUMN_BASE = 0.020
KNOB_CENTER = (0.066, COLUMN_Y-0.023, 0.015)
KNOB_RADIUS = 0.024
PINION_PITCH_RADIUS = 0.012
PINION_TEETH = 16
RACK_PITCH = math.tau * PINION_PITCH_RADIUS / PINION_TEETH
COUPLER_SEAM = -0.049
SLEEVE_TRAVEL = 0.013
SLEEVE_GRIP_Z = -0.004
SLEEVE_GRIP_RADIUS = 0.0135
SLEEVE_GRIP_HEIGHT = 0.006
SLEEVE_DETENT_RATE_N_M = 155.0
SLEEVE_DETENT_LIMIT_N = 0.72
ROTOR_TOP = -0.064
ROTOR_GRIP_Z = -0.007
ROTOR_GRIP_RADIUS = 0.0105
ROTOR_GRIP_HEIGHT = 0.006
ROTOR_LENGTH = 0.115
ROTOR_TIP = ROTOR_TOP - ROTOR_LENGTH
ROTOR_MARK = ROTOR_TIP + 0.06665
PANEL_ANGLE = math.radians(21.0)
PANEL_CENTER = (0.0, -0.0616, 0.1035)
KEY_CENTER_UV = (-0.0210, -0.055)
KEY_RADIUS = 0.0090
KEY_TRAVEL = 0.0019

BEAKER_HEIGHT = 0.125
BEAKER_INNER_RADIUS = 0.04265
BEAKER_FLOOR = 0.0042
BEAKER_FOOT_RADIUS = 0.040
CARRIER_FLOOR = 0.005
CARRIER_GRIP = (0.0, -0.113, 0.076)
CARRIER_OUTER_R = 0.052
CARRIER_INNER_R = 0.0461
# The distinct bottom land and eased interior heel are included in the visual shell.
BEAKER_PROFILE = (
    (0.0, 0.0008), (0.031, 0.0008), (0.0375, 0.00015),
    (0.040, 0.0), (0.0421, 0.00075), (0.0435, 0.0020),
    (0.0445, 0.0042), (0.0450, 0.0090), (0.0450, 0.110),
    (0.0452, 0.117), (0.0460, 0.122), (0.0460, 0.1237),
    (0.0453, 0.1249), (0.0444, 0.1250), (0.0436, 0.1243),
    (0.0432, 0.1216), (0.04265, 0.115), (0.04265, 0.010),
    (0.0419, 0.0070), (0.0405, 0.0055), (0.0370, 0.0042),
    (0.0, 0.0042),
)

def fill_height(volume_ml):
    """Invert the frustum segments of the measured/estimated inner profile."""
    volume = volume_ml * 1e-6
    inner = [(r, z) for r, z in reversed(BEAKER_PROFILE[15:-1])]
    for (r0, z0), (r1, z1) in zip(inner, inner[1:]):
        h = z1 - z0
        segment = math.pi * h * (r0*r0 + r0*r1 + r1*r1) / 3
        if volume <= segment:
            lo, hi = 0.0, h
            for _ in range(30):
                mid = (lo + hi) * 0.5
                rm = r0 + (r1 - r0) * mid / h
                used = math.pi * mid * (r0*r0 + r0*rm + rm*rm) / 3
                if used < volume:
                    lo = mid
                else:
                    hi = mid
            return z0 + (lo + hi) * 0.5
        volume -= segment
    raise ValueError("sample fill is above the useful beaker profile")

def panel_point(u, v, offset=0.0):
    c, s = math.cos(PANEL_ANGLE), math.sin(PANEL_ANGLE)
    x, y, z = PANEL_CENTER
    return (x + u, y + s*v - c*offset, z + c*v + s*offset)

def mixture_viscosity_cp(mass_fraction, temperature_c):
    """Cheng 2008, equations 1–5, mPa·s (numerically identical to cP)."""
    t = temperature_c
    water = 1.790 * math.exp((-1230.0 - t)*t/(36100.0 + 360.0*t))
    glycerol = 12100.0 * math.exp((-1233.0 + t)*t/(9900.0 + 70.0*t))
    a = 0.705 - 0.0017*t
    b = (4.9 + 0.036*t) * a**2.5
    c = mass_fraction
    weight = 1.0 - c + a*b*c*(1.0-c)/(a*c+b*(1.0-c))
    return water**weight * glycerol**(1.0-weight)
