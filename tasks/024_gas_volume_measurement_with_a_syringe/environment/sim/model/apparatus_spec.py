"""Single source of truth for gas syringe + conical flask tilting cradle geometry."""
import math

# Coordinate frame: apparatus origin on table surface (Z=0), operator/robot on -Y facing +Y.
# -X is left (conical flask tilting cradle), +X is right (retort stand, 100 mL gas syringe, scale rail).

# --- 100 mL Borosilicate Glass Gas Syringe (RSC / Smith Scientific style) ---
SYRINGE_AXIS_Y = -0.015
SYRINGE_AXIS_Z = 0.220
SYRINGE_BARREL_OD = 0.0380
SYRINGE_BARREL_ID = 0.0334
SYRINGE_AREA_M2 = math.pi * (SYRINGE_BARREL_ID * 0.5) ** 2  # 8.7616e-4 m^2
SYRINGE_SPAN_100ML = 100e-6 / SYRINGE_AREA_M2               # 0.114134 m (1.14134 mm / mL)
SYRINGE_M_PER_ML = SYRINGE_SPAN_100ML / 100.0

SYRINGE_NOZZLE_TIP_X = 0.0100
SYRINGE_NOZZLE_ROOT_X = 0.0335
SYRINGE_NOZZLE_OD = 0.0052
SYRINGE_BARREL_FRONT_X = 0.0335
SYRINGE_ZERO_X = 0.0480
SYRINGE_HUNDRED_X = SYRINGE_ZERO_X + SYRINGE_SPAN_100ML     # 0.162134 m
SYRINGE_BARREL_REAR_X = 0.2140                              # Crisp barrel proportion matching RSC photo
SYRINGE_FLANGE_OD = 0.0472

PLUNGER_OD = 0.0331
PLUNGER_BODY_LEN = 0.1460
PLUNGER_STEM_LEN = 0.0560                                   # Exposed clear glass stem & thumb disk right of flange!
PLUNGER_THUMB_OD = 0.0345
PLUNGER_INITIAL_ML = 5.0
PLUNGER_MIN_ML = 0.0
PLUNGER_MAX_ML = 100.0


def volume_to_x(volume_ml: float) -> float:
    return SYRINGE_ZERO_X + float(volume_ml) * SYRINGE_M_PER_ML


def x_to_volume(x_m: float) -> float:
    return (float(x_m) - SYRINGE_ZERO_X) / SYRINGE_M_PER_ML


PLUNGER_INITIAL_X = volume_to_x(PLUNGER_INITIAL_ML)         # 0.053707 m

# --- Retort Stand & Clamp (Blue steel base + stainless rod + bosshead + 3-prong clamp) ---
STAND_BASE_CENTER_X = 0.153
STAND_BASE_CENTER_Y = 0.015
STAND_BASE_SIZE = (0.194, 0.128, 0.013)
STAND_ROD_X = 0.154
STAND_ROD_Y = 0.054
STAND_ROD_RADIUS = 0.0056
STAND_ROD_HEIGHT = 0.345
CLAMP_GRIP_X = 0.180                                        # Clamps barrel behind 100 mL scale

# --- Parallel Precision Reading Rail & Dual Markers ---
RAIL_Y = -0.062
RAIL_Z = 0.148
RAIL_X_MIN = -0.028
RAIL_X_MAX = 0.214
RAIL_BAR_HEIGHT = 0.022
RAIL_BAR_DEPTH = 0.016
RAIL_LEFT_GRIP_X = -0.016
RAIL_LEFT_GRIP_LEN = 0.024

MARKER_POINTER_TIP_Z = SYRINGE_AXIS_Z - SYRINGE_BARREL_OD * 0.5 - 0.0030  # 0.1980 m (3.0 mm below barrel)
MARKER1_INIT_X = 0.0180                                     # Parked left of 0 mL
MARKER1_MIN_X = 0.0100
MARKER1_MAX_X = 0.0720

MARKER2_INIT_X = volume_to_x(85.0)                          # 0.14501 m (parked at 85 mL)
MARKER2_MIN_X = 0.0620
MARKER2_MAX_X = 0.1740

# Marker 2 cam lock lever (pivots around Y axis in Marker2 local frame)
LOCK_LEVER_LOCAL_PIVOT = (0.0, -0.020, -0.014)
LOCK_LEVER_LENGTH = 0.026
LOCK_BASE_ANGLE_DEG = 72.0  # Horizontal-right when unlocked -> clears all scale digits!
LOCK_UNLOCKED_DEG = 0.0
LOCK_ENGAGED_DEG = 75.0
LOCK_THRESHOLD_DEG = 62.0

# --- Left Conical Flask Tilting Cradle Assembly (Rear-mounted yoke -> unobstructed front view!) ---
CRADLE_BASE_CENTER_X = -0.178
CRADLE_BASE_CENTER_Y = -0.018
CRADLE_BASE_SIZE = (0.160, 0.140, 0.014)                    # X in [-0.258, -0.098], Y in [-0.088, +0.052]
CRADLE_BRACE_PAD_POS = (-0.234, -0.052, 0.018)              # Left-hand brace pad center top
CRADLE_PIVOT = (-0.168, -0.023, 0.078)                      # Axis +Y; +angle tilts flask top toward +X
CRADLE_REAR_YOKE_Y = 0.028                                  # Rear-mounted sturdy dual-bearing yoke (clear front!)
CRADLE_UPRIGHT_DEG = 0.0
CRADLE_STOP_DEG = 65.0
CRADLE_POUR_TRIGGER_DEG = 46.0

# Flask geometry in cradle-local coordinates (origin at CRADLE_PIVOT when angle=0)
FLASK_BASE_LOCAL_Z = 0.034 - CRADLE_PIVOT[2]                # -0.044 m (world Z = 0.034 m)
FLASK_BASE_OD = 0.0640
FLASK_INNER_FLOOR_LOCAL_Z = FLASK_BASE_LOCAL_Z + 0.0024
FLASK_INNER_RADIUS = 0.0295
FLASK_HEIGHT = 0.1060
FLASK_NECK_OD = 0.0252
FLASK_NECK_ID = 0.0204
FLASK_RIM_OD = 0.0290

# Rubber bung & glass elbow outlet in cradle-local coords
BUNG_TOP_LOCAL_Z = FLASK_BASE_LOCAL_Z + FLASK_HEIGHT + 0.016
ELBOW_EXIT_ANGLE_DEG = 32.0  # Angled up-right for smooth tube arc upright & tilted
ELBOW_EXIT_LOCAL = (0.028, 0.0, BUNG_TOP_LOCAL_Z + 0.032)   # World at 0 deg: (-0.146, -0.023, 0.178)

# Cradle handle in cradle-local coords: positioned on right-front CLEAR of flask front silhouette!
HANDLE_LOCAL_CENTER = (0.044, -0.056, 0.062)                # World at 0 deg: (-0.124, -0.079, 0.140)
HANDLE_GRIP_RADIUS = 0.0086
HANDLE_GRIP_LEN = 0.044

# Inner sample vial in cradle-local coords (mounted cleanly visible inside conical flask above vinegar)
VIAL_LOCAL_POS = (0.003, -0.002, FLASK_BASE_LOCAL_Z + 0.043)
VIAL_OD = 0.0140
VIAL_HEIGHT = 0.025
VIAL_TILT_DEG = 14.0

# Delivery tubing (amber latex tube from flask elbow exit to syringe nozzle)
TUBE_OD = 0.0082
TUBE_ID = 0.0046
TUBE_ARC_LENGTH = 0.238
TUBE_RIGHT_END_WORLD = (SYRINGE_NOZZLE_TIP_X + 0.012, SYRINGE_AXIS_Y, SYRINGE_AXIS_Z)

# --- Chemical Reaction Parameters ---
VINEGAR_VOLUME_ML = 10.0
BAKING_SODA_MASS_G = 0.10
TARGET_GAS_VOLUME_ML = 27.0
REACTION_TAU_S = 1.85
