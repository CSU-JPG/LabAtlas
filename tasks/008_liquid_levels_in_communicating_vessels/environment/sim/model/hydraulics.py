"""Volume-conserving communicating-vessel approximation in SI units."""
from math import acos, expm1, pi, sin, sqrt
import numpy as np

GRAVITY = 9.81
CUP_RADIUS = .0238
CUP_FLOOR = .003
CUP_RIM = .072
SPOUT = np.array([-.0315, 0., .0708])
# Disk quadrature for the residual volume of a tilted upright-axis beaker.
_GRID = np.linspace(-CUP_RADIUS, CUP_RADIUS, 81)
_X, _Y = np.meshgrid(_GRID, _GRID)
_DISC = _X*_X + _Y*_Y <= CUP_RADIUS**2
_SAMPLES = np.column_stack((_X[_DISC],_Y[_DISC]))
CUP_AREA = pi * CUP_RADIUS**2
_CUP_DEPTH = CUP_RIM - CUP_FLOOR
_CELL = CUP_AREA / len(_SAMPLES)


def cup_exit(rotation):
    up=rotation[2]
    lateral=np.linalg.norm(up[:2])
    rim=np.r_[-CUP_RADIUS*up[:2]/max(lateral,1e-12),CUP_RIM]
    return SPOUT if up@SPOUT <= up@rim else rim


def cup_retention(rotation, exit_point, volume):
    up = rotation[2]
    if up[2] <= .02:
        return 0.
    plane = float(up @ exit_point)
    # Below this conservative plane every projected column fits. This is the
    # common case for a partially filled upright receiver.
    minimum = (plane - CUP_RADIUS * np.linalg.norm(up[:2])) / up[2]
    if volume <= CUP_AREA * max(0., min(_CUP_DEPTH, minimum - CUP_FLOOR)):
        return volume
    local_z = (plane - _SAMPLES @ up[:2]) / up[2]
    return float(np.clip(local_z - CUP_FLOOR, 0., _CUP_DEPTH).sum() * _CELL)


def receiver_intercepts(position, rotation, outlet):
    # Intersect the falling stream with the real, possibly tilted beaker mouth.
    local_outlet = rotation.T @ (outlet - position)
    vertical = rotation[2]
    if vertical[2] <= 1e-9 or local_outlet[2] <= CUP_RIM:
        return False
    fall = (local_outlet[2] - CUP_RIM) / vertical[2]
    crossing = local_outlet[:2] - fall * vertical[:2]
    return bool(np.linalg.norm(crossing) < CUP_RADIUS)


class Branch:
    def __init__(self, rings, lower):
        self.rings = np.asarray(rings)
        z = self.rings[:, 2]
        self.z = np.r_[lower, z[z > lower]]
        self.radius = np.interp(self.z, z, self.rings[:, 3])
        r1, r2 = self.radius[:-1], self.radius[1:]
        self.v = np.r_[0., np.cumsum(pi * np.diff(self.z) * (r1*r1 + r1*r2 + r2*r2)/3.)]

    def volume(self, height):
        return float(np.interp(height, self.z, self.v))

    def height(self, volume):
        return float(np.interp(volume, self.v, self.z))

    def cross_section(self, height):
        return np.array([np.interp(height, self.rings[:,2], self.rings[:,i]) for i in (0,1,3)])


class Water:
    def __init__(self, geometry, params):
        self.geo = geometry
        self.params = params
        self.base_level = geometry["axis_z_m"] + geometry["manifold_inner_radius_m"]
        self.branches = [Branch(r, self.base_level) for r in geometry["branches"]]
        self.volumes = np.array([b.volume(params["initial_head_m"]) for b in self.branches])
        self.source = params["dose_ml"] * 1e-6
        self.receiver = 0.
        self.spill = 0.
        self.filled = 0.
        self.drained = 0.
        self.funnel_volume = 0.
        self.fill_rate = 0.
        self.outflow = 0.
        self.valve_aperture_m2 = 0.
        self.receiver_spill = 0.
        self.source_lip = None
        self.initial_total = float(self.volumes.sum()) + self.source

    @property
    def heights(self):
        return np.array([b.height(v) for b, v in zip(self.branches, self.volumes)])

    def balance_error_ml(self):
        stored = self.volumes.sum() + self.source + self.funnel_volume + self.receiver
        return 1e6 * (stored + self.spill - self.initial_total)

    def _feed_manifold(self, amount, dt):
        # The funnel and downcomer carry a small transient volume. Once in the
        # wide common base, incoming water mainly raises the shared head.
        self.funnel_volume += amount
        if self.funnel_volume <= 0.:
            return
        response = self.params.get("funnel_response_s",.24)
        delivered = self.funnel_volume * -expm1(-dt/response)
        self.funnel_volume -= delivered
        areas = np.array([pi*b.cross_section(h)[2]**2 for b,h in zip(self.branches,self.heights)])
        # Allow a small local rise by the feed tube while the jet is flowing.
        local = self.params.get("near_inlet_fraction",.04)
        self.volumes += delivered * (1-local) * areas / areas.sum()
        self.volumes[-1] += delivered * local

    def _pour(self, position, rotation, funnel, dt):
        exit_point=cup_exit(rotation)
        self.source_lip = position + rotation @ exit_point
        up = rotation[2]
        if self.source < 1e-9 or up[2] > .98:
            return 0.
        # The first escape point is the lower of the pointed spout and the circular rim.
        capacity = cup_retention(rotation, exit_point, self.source)
        amount = min(self.source, max(0, self.source-capacity), self.params["pour_limit_ml_s"] * 1e-6 * dt)
        self.source -= amount
        inside = (.002 < self.source_lip[2]-funnel[2] < .11
                  and np.linalg.norm(self.source_lip[:2]-funnel[:2]) < self.geo["funnel_clear_radius_m"]-.004)
        if inside:
            self.filled += amount
            return amount
        self.spill += amount
        return 0.

    def step(self, dt, cup_position, cup_rotation, funnel, valve_rad, receiver_catches,
             *, receiver_rotation=None):
        incoming = self._pour(cup_position, cup_rotation, funnel, dt)
        self.fill_rate = incoming / dt
        self._feed_manifold(incoming,dt)
        h = self.heights
        r = self.geo["outlet_radius_m"]
        offset = 2 * .00525 * sin(abs(pi/2 - np.clip(valve_rad, 0., pi/2))*.5)
        area = (2*r*r*acos(offset/(2*r))-offset*sqrt(r*r-.25*offset*offset)) if offset < 2*r else 0.
        self.valve_aperture_m2 = area
        # A shared node redistributes pressure head through the wet manifold.
        desired = self.params["exchange_m2_s"] * (h-h.mean()) * dt
        donors = np.minimum(np.maximum(desired,0),self.volumes)
        weights = np.maximum(-desired,0)
        if weights.sum() > 0:
            self.volumes += donors.sum()*weights/weights.sum()-donors
        for i,b in enumerate(self.branches):
            overflow = max(float(self.volumes[i] - b.v[-1]),0.)
            self.volumes[i] -= overflow
            self.spill += overflow
        head = max(float(h.mean()) - self.geo["outlet_m"][2], 0.)
        self.outflow = min(self.params["discharge_coefficient"] * area * sqrt(2*GRAVITY*head) * dt, self.volumes.sum())
        share = self.volumes / self.volumes.sum() if self.volumes.sum() else self.volumes.copy()
        self.volumes -= self.outflow * share
        self.drained += self.outflow
        if receiver_catches:
            self.receiver += self.outflow
        else:
            self.spill += self.outflow
        self.receiver_spill = 0.
        if self.receiver > 0.:
            if receiver_rotation is None:
                # A standalone circuit preview supplies no pose.
                retained = CUP_AREA * (SPOUT[2] - CUP_FLOOR)
            else:
                retained = cup_retention(receiver_rotation, cup_exit(receiver_rotation), self.receiver)
            self.receiver_spill = min(max(0., self.receiver - retained),
                                      self.params["pour_limit_ml_s"] * 1e-6 * dt)
            self.receiver -= self.receiver_spill
            self.spill += self.receiver_spill
        assert abs(self.balance_error_ml()) < 1e-6

