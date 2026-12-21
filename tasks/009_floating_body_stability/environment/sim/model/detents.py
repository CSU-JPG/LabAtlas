"""Interpret a shaft's pose and real contact against the authored slot."""

from math import hypot

def shaft_section(row, track):
    """Return the shaft's axial and vertical extent inside the original acrylic."""
    _, y, z = row["shaft_m"]
    rotation = row["shaft_rotation_hull"]
    y_axis = abs(rotation[1][1])
    if y_axis < .5:
        return None
    slope = rotation[2][1] / rotation[1][1]
    mount = track["mount_y_m"]
    near, far = mount - .0025 - y, mount + .0025 - y
    lower, upper = sorted((z + slope * near, z + slope * far))
    section_radius_z = track["shaft_radius_m"] * hypot(1., slope)
    return y_axis, near, far, lower - section_radius_z, upper + section_radius_z


def detent_state(row, track):
    x, y, _ = row["shaft_m"]
    radius = track["shaft_radius_m"]
    section = shaft_section(row, track)
    if section is None:
        return False, False
    y_axis, near, far, bottom, top = section
    mount = track["mount_y_m"]
    in_row = (abs(y - mount) <= .0027
              and max(abs(near), abs(far)) / y_axis <= track["shaft_half_length_m"]
              and abs(x) <= track["half_width_m"] - radius
              and bottom >= track["bottom_m"] - .0008
              and top <= track["ceiling_m"] + .0006)
    clear = in_row and bottom >= track["tooth_top_m"] + .00020
    pitch = track["pitch_m"]
    at_mark = abs(x - round(x / pitch) * pitch) <= .0015
    rail_support = any(
        contact["impulse_Ns"] > 1e-7
        and track["stem_collider"] in contact["colliders"]
        and any(path.startswith(track["rail_path"]) for path in contact["colliders"])
        for contact in row["instrument_contacts"]
    )
    seated = in_row and at_mark and bottom < track["tooth_top_m"] - .0006 and rail_support
    return seated, clear
