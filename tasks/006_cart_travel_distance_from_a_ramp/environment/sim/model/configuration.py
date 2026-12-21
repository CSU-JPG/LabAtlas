import math

def experiment_settings(value):
    """Read the single experiment definition used by scene, control and scoring."""
    if not isinstance(value, dict):
        raise ValueError("experiment requires heights_m and repeats_per_height")
    heights = value.get("heights_m")
    repeats = value.get("repeats_per_height")
    if (not isinstance(heights, list) or not heights or
            any(type(h) not in (int, float) or not math.isfinite(h) or h <= 0 for h in heights) or
            any(a >= b for a, b in zip(heights, heights[1:]))):
        raise ValueError("experiment.heights_m must contain increasing positive heights")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("experiment.repeats_per_height must be a positive integer")
    return {"heights_m": [float(h) for h in heights], "repeats_per_height": repeats}
