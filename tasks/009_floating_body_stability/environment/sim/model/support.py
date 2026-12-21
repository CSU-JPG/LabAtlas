"""Recover opposed finger loads from contacts on the two faces of the sail."""

HULL = "/World/Equipment/H2MKII/Hull"
LEFT = "/World/Robots/PiPER_Left_Mount/Robot/link6/tcp/Revo2/"
SAIL = HULL + "/Sail/Collision/"
GRIP_FORCE_SAMPLES = 12
MIN_FIRM_GRIP_N = 1.2
TARGET_PAD_FORCE_N = 4.0
LEFT_DIGITS = ("thumb", "index", "middle", "ring", "pinky")
PAD_ACTORS = {f"{digit}_distal_Link": i for i, digit in enumerate(LEFT_DIGITS)}
MIN_FINGER_LOAD_N = .20
LEFT_SAIL_HOLD_POINT_M = (-.064, -.020, .153)
TRIM_WHEEL = "/World/Equipment/H2MKII/TrimMount/TrimWeight"


def trim_probe_contact(row, side="right"):
    """Return pad contact and its normal impulse on the wheel along the sail's X axis."""
    axis = [col[0] for col in row["hull_rotation"]]
    touched = False
    impulse_x = 0.
    hand_path = f"/PiPER_{side.title()}_Mount/"
    for pair in row["contacts"]:
        if TRIM_WHEEL not in pair["actors"] or not any(
                path.startswith(TRIM_WHEEL + "/DiscCollider/") for path in pair["colliders"]):
            continue
        side = pair["actors"].index(TRIM_WHEEL)
        other = pair["actors"][1-side]
        if hand_path not in other or not other.endswith("_distal_Link"):
            continue
        touched = True
        sign = 1 if side == 0 else -1
        for impulse in pair["impulses_Ns"]:
            impulse_x += sign * sum(a*j for a, j in zip(axis, impulse))
    return touched, impulse_x


def sail_pad_contacts(row, side="left"):
    root = LEFT.replace("_Left_", f"_{side.title()}_")
    origin = row["hull_position_m"]
    axis = [direction[1] for direction in row["hull_rotation"]]
    for contact in row["contacts"]:
        if HULL not in contact["actors"] or not any(
                path.startswith(SAIL) for path in contact["colliders"]):
            continue
        left_actor = next((actor.removeprefix(root) for actor in contact["actors"]
                           if actor.startswith(root)), "")
        pad = PAD_ACTORS.get(left_actor)
        if pad is None:
            continue
        points = contact.get("points_m", ())
        depths = [sum(direction * (coordinate - center)
                      for direction, coordinate, center in zip(axis, position, origin))
                  for position in points]
        on_face = [point for point, y in zip(points, depths)
                   if (y <= -.021 if pad == 0 else y >= -.019)]
        if on_face:
            yield pad, contact["impulse_Ns"], on_face


def digit_pad_impulses(row, side="left"):
    pads = [0.] * len(LEFT_DIGITS)
    for pad, impulse, _ in sail_pad_contacts(row, side):
        pads[pad] += impulse
    return pads


def pad_impulses(row, whole_hand=False):
    pads = digit_pad_impulses(row)
    return pads[0], sum(pads[1:] if whole_hand else pads[1:3])


def digit_contact_centres(row):
    origin = row["hull_position_m"]
    axes = [[direction[i] for direction in row["hull_rotation"]] for i in (0, 2)]
    moments = [[0., 0.] for _ in LEFT_DIGITS]
    impulses = [0.] * len(LEFT_DIGITS)
    for pad, impulse, points in sail_pad_contacts(row):
        centre = [sum(point[i] for point in points) / len(points) - origin[i] for i in range(3)]
        for i, axis in enumerate(axes):
            moments[pad][i] += impulse * sum(a * x for a, x in zip(axis, centre))
        impulses[pad] += impulse
    return [tuple(component / impulse for component in moment) if impulse else None
            for moment, impulse in zip(moments, impulses)]


def opposed_fingers(row, whole_hand=False):
    thumb, finger = pad_impulses(row, whole_hand)
    return thumb > 0., finger > 0.


def average_pad_force(samples, hz):
    return [hz * sum(side) / len(samples) for side in zip(*samples)]


def firm_grip(row):
    forces = row.get("left_grip_force_N", ())
    return bool(row["left_support"] and len(forces) == 2 and min(forces) >= MIN_FIRM_GRIP_N)


def whole_hand_grip(row):
    digit_forces = row.get("left_digit_force_N", ())
    return (firm_grip(row) and len(digit_forces) == len(LEFT_DIGITS)
            and min(digit_forces) >= MIN_FINGER_LOAD_N)
