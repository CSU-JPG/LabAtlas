"""Read the four IEC EM2832-001 selectors from a calibrated wrist RGB frame."""
import numpy as np
from scipy.ndimage import map_coordinates

# Fixed geometry of the four scale centers and the ivory index mark on each cap.
DECADES = (("1000", -.088), ("100", -.038), ("10", .012), ("1", .062))
INDEX_Z_M = .0711
INDEX_RADIUS_M = .01175
STEP_DEG = 30.


def project_pixels(points, params):
    """Project world points with the calibration paired with the Harbor image."""
    extrinsic = np.asarray(params["extrinsic_cv"], dtype=float)
    camera = np.column_stack([points, np.ones(len(points))]) @ extrinsic.T
    if np.any(camera[:, 2] <= 0.):
        raise RuntimeError("A selector is behind the wrist camera")
    pixels = camera @ np.asarray(params["intrinsic_cv"], dtype=float).T
    return pixels[:, :2] / pixels[:, 2:] - .5


def read_decades(rgb, params, box_origin_m):
    """Detect the index mark at one of the eleven printed positions on each knob."""
    expected = tuple(int(size) for size in params["image_size"])
    if rgb.ndim != 3 or tuple(rgb.shape[:2][::-1]) != expected:
        raise RuntimeError(f"Wrist image shape {rgb.shape} did not match camera resolution {expected}")
    gray = rgb[..., :3].mean(axis=2, dtype=np.float32)
    height, width = gray.shape
    angles = np.deg2rad(STEP_DEG * np.arange(11))
    radial = np.column_stack([np.sin(angles), np.cos(angles)])
    tangent = np.column_stack([np.cos(angles), -np.sin(angles)])
    radii = INDEX_RADIUS_M + np.linspace(-.00072, .00072, 5)
    # At every scale position, sample the mark and two patches on the adjacent cap.
    across = np.array([0., -.00235, .00235])[:, None] + [-.00036, 0., .00036]
    patches = (radial[:, None, None, None, :] * radii[None, None, :, None, None] +
               tangent[:, None, None, None, :] * across[None, :, None, :, None])
    digits, evidence = {}, {}
    for multiple, x in DECADES:
        offsets = patches.reshape(-1, 2) + [x, 0.]
        world = np.column_stack([offsets, np.full(len(offsets), INDEX_Z_M)]) + box_origin_m
        pixels = project_pixels(world, params)
        xy = pixels.reshape(len(angles), -1, 2)
        x_pixels, y_pixels = xy[..., 0], xy[..., 1]
        visible = ((x_pixels >= 1) & (x_pixels < width - 1) &
                   (y_pixels >= 1) & (y_pixels < height - 1)).all(axis=1)
        candidates = np.flatnonzero(visible)
        if len(candidates) < 2:
            raise RuntimeError(f"The ×{multiple} index and a comparison position must be in view")
        px, py = xy[visible].reshape(-1, 2).T
        sampled = map_coordinates(gray, [py, px], order=1).reshape(
            len(candidates), len(across), len(radii), across.shape[1])
        means = sampled.mean(axis=(2, 3))
        contrast = means[:, 0] - means[:, 1:].mean(axis=1)
        runner_up, digit = np.argsort(contrast)[-2:]
        strength = float(contrast[digit])
        margin = strength - float(contrast[runner_up])
        if strength < 23. or margin < 13.:
            raise RuntimeError(f"The ×{multiple} wrist index is ambiguous "
                               f"(contrast {strength:.1f}, margin {margin:.1f})")
        digits[multiple] = int(candidates[digit])
        evidence[multiple] = {"contrast":round(strength, 1), "margin":round(margin, 1), "visible_positions":len(candidates)}
    return digits, evidence
