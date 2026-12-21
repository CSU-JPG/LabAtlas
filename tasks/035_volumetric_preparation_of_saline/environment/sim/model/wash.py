"""A compliant wash-bottle chamber driven by measured opposed barrel contacts."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def opposed_contacts(by_digit):
    thumbs = by_digit.get("thumb", ())
    others = [patches for digit, patches in by_digit.items() if digit != "thumb"]
    if not thumbs or not others:
        return None, []

    thumb = max(thumbs, key=lambda patch: patch[1])
    primary = [max(patches, key=lambda patch: patch[1]) for patches in others]
    opposed = [patch for patch in primary if float(thumb[3] @ patch[3]) < -.65]
    if opposed:
        return thumb, opposed

    # A stronger edge contact can hide usable pressure on the opposite side of the barrel.
    pairs = ((a, b) for a in thumbs for patches in others for b in patches
             if float(a[3] @ b[3]) <= -.5)
    pair = max(pairs, key=lambda pair: min(pair[0][1], pair[1][1]), default=None)
    return (pair[0], [pair[1]]) if pair else (None, [])


class SqueezeTravel:
    def __init__(self, runtime):
        self.runtime = runtime
        self.last_target = self.reference = None
        self.missed_ticks = self.settled_ticks = self.contact_ticks = 0
        self.chains = {}
        self.finger_indices = [index for joints in runtime.digits.values() for index in joints]

    def read(self, center, attitude, band):
        r = self.runtime
        pads = {}
        for digit, actor, force, point in r.wash_pads:
            if force < .8:
                continue
            radial = attitude.inv().apply(np.asarray(point) - center)
            if not band[0] <= radial[2] <= band[1] or np.linalg.norm(radial[:2]) <= .01:
                continue
            radial[2] = 0.
            unit = attitude.apply(radial / np.linalg.norm(radial))
            pads.setdefault(digit, []).append((actor, force, point, unit))
        thumb, opposing = opposed_contacts(pads)
        if not opposing:
            self.contact_ticks = 0
            self.missed_ticks += 1
            if self.missed_ticks >= round(.15*r.hz):
                self.last_target = self.reference = None
                self.settled_ticks = 0
            return 0.
        self.missed_ticks = 0
        self.contact_ticks += 1
        if self.reference is None:
            if self.last_target is not None and np.max(np.abs((r.target-self.last_target)[self.finger_indices])) < .0003:
                self.settled_ticks += 1
            else:
                self.settled_ticks = 0
            self.last_target = r.target.copy()
            # A supported grip can establish its neutral position even with a moving target.
            if self.settled_ticks >= round(.14*r.hz) or self.contact_ticks >= round(.40*r.hz):
                self.reference = self.last_target
            return 0.

        # At real opposed contacts, extra commanded finger travel drives the compliant chamber.
        from .kinematics import transform

        measured = r.robot.get_dof_positions().numpy()[0]
        p, q = (part.numpy() for part in r.wrist.get_world_poses())
        wrist = transform(p[0], Rotation.from_quat(q[0], scalar_first=True))

        def inward(pad):
            actor, _, point, normal = pad
            if actor not in self.chains:
                chain = r.kin.chain(actor, r.kin.wrist)
                indices = [r.names.index(joint.name) for joint in chain if joint.axis is not None]
                self.chains[actor] = chain, indices
            chain, indices = self.chains[actor]
            actual = r.kin.follow(chain, wrist, measured[indices])
            local = np.linalg.solve(actual, np.r_[point, 1.])
            neutral = r.kin.follow(chain, wrist, self.reference[indices]) @ local
            target = r.kin.follow(chain, wrist, r.target[indices]) @ local
            return float((neutral[:3] - target[:3]) @ normal)

        return max(0., 1000. * (inward(thumb) + max(inward(pad) for pad in opposing)))


class Chamber:
    def __init__(self, onset_mm, full_mm, capacity_ml, dt):
        self.onset = onset_mm
        self.scale = capacity_ml / (full_mm - onset_mm)
        self.capacity = capacity_ml
        self.dt = dt
        self.filter_gain = 1 - math.exp(-dt / .045)
        self.filtered_travel_mm = self.compression_ml = self.expelled_ml = 0.0

    def step(self, travel_mm):
        self.filtered_travel_mm += self.filter_gain * (travel_mm - self.filtered_travel_mm)
        target = min(self.capacity, max(0.0, (self.filtered_travel_mm - self.onset) * self.scale))
        # Keep a small deadband around the compressed volume so contact jitter cannot continuously pump.
        deadband = .10
        self.compression_ml = min(
            max(self.compression_ml, max(0.0, target - deadband)),
            min(self.capacity, target + deadband),
        )
        if target == 0:
            self.compression_ml = 0.0
        self.expelled_ml = min(self.expelled_ml, self.compression_ml)
        if travel_mm <= self.onset:
            return 0.0
        volume = min(18.0 * self.dt, self.compression_ml - self.expelled_ml)
        self.expelled_ml += volume
        return volume
