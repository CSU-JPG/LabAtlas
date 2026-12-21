"""Hydrostatic forces for the H2 MKII rectangular hull, in SI units."""

import numpy as np

from .geometry import HULL, TANK, WALL, WATER


# Linear angular resistance about the hull's local x, y (roll), and z axes,
# in N m s/rad. The roll estimate targets underdamped model-scale decay;
# it is not a coefficient measured on the physical H2 MKII.
ANGULAR_DRAG = np.array((0.65, 0.075, 0.08))


class Hydrostatics:
    def __init__(self, width=HULL[0], length=HULL[1], height=HULL[2], water_z=WATER,
                 *, tank_origin=None, tank_axes=None):
        self.height = height
        self.tank_origin = np.zeros(3) if tank_origin is None else np.asarray(tank_origin)
        self.tank_axes = np.eye(3) if tank_axes is None else np.asarray(tank_axes)
        half_width, half_length = np.array(TANK[:2]) / 2 - WALL
        # In the authored tank frame, the bottom collider ends at z=0.
        self.lower = np.array((-half_width, -half_length, 0.))
        self.upper = np.array((half_width, half_length, water_z - self.tank_origin[2]))
        count = 32
        x = width * ((np.arange(count) + 0.5) / count - 0.5)
        y = length * ((np.arange(count) + 0.5) / count - 0.5)
        self.x, self.y = np.meshgrid(x, y)
        self.cell_area = width * length / count**2

    def loads(self, origin, axes, velocity, spin):
        """Return world buoyancy centre, force and drag torque for one step.

        Each vertical column is clipped at the water plane. The volume integral
        assumes a straight-sided, unflooded hull. Gravity comes from PhysX.
        """
        local_origin = (origin - self.tank_origin) @ self.tank_axes.T
        local_axes = axes @ self.tank_axes.T
        lo = np.zeros_like(self.x)
        hi = np.full_like(self.x, self.height)
        for i in range(3):
            base = local_origin[i] + self.x * local_axes[0, i] + self.y * local_axes[1, i]
            direction = local_axes[2, i]
            if abs(direction) < 1e-12:
                hi = np.where((self.lower[i] <= base) & (base <= self.upper[i]), hi, 0.)
            else:
                a = (self.lower[i] - base) / direction
                b = (self.upper[i] - base) / direction
                lo = np.maximum(lo, np.minimum(a, b))
                hi = np.minimum(hi, np.maximum(a, b))
        depth = np.maximum(hi - lo, 0.)
        total = depth.sum()
        if total == 0:
            return origin, np.zeros(3), np.zeros(3)
        centre = np.array((np.sum(self.x * depth), np.sum(self.y * depth),
                           np.sum(depth * (hi + lo) / 2))) / total
        arm = centre @ axes
        volume = total * self.cell_area
        wet = min(volume / 0.0032, 1.0)
        velocity_at_centre = velocity + np.cross(spin, arm)
        force = -wet * np.array((2.0, 2.0, 67.0)) * velocity_at_centre
        force[2] = max(0, force[2] + 1000 * 9.81 * volume)
        local_spin = axes @ spin
        drag_torque = (-wet * ANGULAR_DRAG * local_spin) @ axes
        return origin + arm, force, drag_torque

