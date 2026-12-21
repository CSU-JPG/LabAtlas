"""Geometry shared by the editable Blender model and PhysX asset generator."""
def suspension(spec):
    frame = spec["frame"]
    span = frame["anchor_half_span_m"]
    height = frame["anchor_height_m"]
    pendulums = spec["pendulums"]
    xs = [-span, *(p["x"] for p in pendulums), span]
    # Piecewise-linear static cable: each concentrated load changes the slope
    # by its weight divided by the horizontal component of cable tension.
    weights = [(p["mass_kg"] + frame["segment_mass_kg"]) * 9.81 for p in pendulums]
    tension = frame["horizontal_tension_estimate_n"]
    slope = -sum(w * (span - p["x"]) for w, p in zip(weights, pendulums)) / (2 * span * tension)
    points = [(xs[0], 0., height)]
    for index, (a, b) in enumerate(zip(xs, xs[1:])):
        points.append((b, 0., points[-1][2] + (b - a) * slope))
        if index < len(weights):
            slope += weights[index] / tension
    return points
