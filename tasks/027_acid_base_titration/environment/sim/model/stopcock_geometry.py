"""Measured stopcock geometry. No simulator, drives, or authored pose mutation."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

from . import tool_kinematics

PIVOT_LOCAL = np.array([0., 0., .075])
GRIP_LOCAL = np.array([.0351, -.028, .075])


def pose_matrix(position, quaternion_wxyz):
    result = tool_kinematics.pose_matrix(position, quaternion_wxyz)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite stopcock pose")
    return result


def angle_degrees(body_matrix, plug_matrix):
    """Unclipped measured rotation about the local +X shaft."""
    relative = np.asarray(body_matrix)[:3, :3].T @ np.asarray(plug_matrix)[:3, :3]
    if not np.isfinite(relative).all():
        raise ValueError("Nonfinite stopcock rotation")
    return math.degrees(math.atan2(relative[2, 1], relative[1, 1]))


def plug_reference_frame(plug_matrix, measured_angle_deg):
    """Recover the closed lever frame while preserving the observed shaft position."""
    plug = np.asarray(plug_matrix, dtype=float)
    rotation = Rotation.from_euler("x", measured_angle_deg, degrees=True).as_matrix()
    reference = plug.copy()
    reference[:3, :3] = plug[:3, :3] @ rotation.T
    shaft_position = plug[:3, 3] + plug[:3, :3] @ PIVOT_LOCAL
    reference[:3, 3] = shaft_position - reference[:3, :3] @ PIVOT_LOCAL
    return reference


def grip_frame(body_matrix, degrees):
    """Requested Panda pinch center for the existing 8 mm-thick lever."""
    body = np.asarray(body_matrix, float)
    if not math.isfinite(degrees) or not 0 <= degrees <= 90:
        raise ValueError("Stopcock target must be within [0, 90] degrees")
    roll = Rotation.from_euler("x", degrees, degrees=True).as_matrix()
    result = np.eye(4)
    result[:3, :3] = body[:3, :3] @ roll @ np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
    local = PIVOT_LOCAL + roll @ (GRIP_LOCAL - PIVOT_LOCAL)
    result[:3, 3] = (body @ np.r_[local, 1.])[:3]
    return result


def _positive(value, name):
    value=float(value)
    if not math.isfinite(value) or value<=0:
        raise ValueError(name+' must be positive and finite')
    return value


def closing_profile(angle_deg, *, dt=1/240, segment_seconds=.35, settle_seconds=.1):
    """Desired angle samples for <=1-degree quintic closing segments.

    `segment_seconds` may be one duration or the preflight duration of each
    segment. The default mirrors ValveController's minimum duration only.
    """
    angle=float(angle_deg);dt=_positive(dt,'dt')
    if not math.isfinite(angle) or not 0<=angle<=90:
        raise ValueError('Valve angle must be within [0,90] degrees')
    settle=float(settle_seconds)
    if not math.isfinite(settle) or settle<0:raise ValueError('Invalid settle time')
    if angle==0:return ()
    count=max(1,math.ceil(angle))
    if isinstance(segment_seconds,(int,float)):
        durations=[_positive(segment_seconds,'segment duration')]*count
    else:
        durations=[_positive(t,'segment duration') for t in segment_seconds]
        if len(durations)!=count:raise ValueError('One duration is required per closing segment')
    out=[]
    for i,seconds in enumerate(durations):
        start=angle*(1-i/count);end=angle*(1-(i+1)/count)
        steps=max(1,math.ceil(seconds/dt))
        for k in range(1,steps+1):
            u=k/steps;smooth=u**3*(10+u*(-15+6*u))
            out.append(start+(end-start)*smooth)
        out.extend([end]*math.ceil(settle/dt))
    return tuple(out)


def predicted_tail_ml(inventory_ml, angle_samples, *, dt=1/240, vertical=1.,
                      angle_error_deg=0., outlet_air_ml=0.):
    """Forecast the same explicit Euler gravity law as process.advance.

    `angle_error_deg` is a conservative upper-angle allowance, not a readback or
    a sensor correction. When the outlet contains air, total displacement
    consists of displaced air plus discharged liquid. Liquid head decreases
    only after air displacement. Flow coefficient 0.8 is the task model.
    """
    volume=float(inventory_ml);dt=_positive(dt,'dt');vertical=float(vertical)
    error=float(angle_error_deg)
    if not math.isfinite(volume) or volume<0:raise ValueError('Invalid inventory')
    if not math.isfinite(vertical) or not 0<=vertical<=1:raise ValueError('Invalid vertical factor')
    if not math.isfinite(error) or error<0:raise ValueError('Invalid angle allowance')
    air = float(outlet_air_ml)
    if not math.isfinite(air) or not 0. <= air <= volume:
        raise ValueError("Outlet air displacement must be within the available inventory")
    initial=volume
    initial_air = air
    for sample in angle_samples:
        angle=float(sample)
        if not math.isfinite(angle) or not 0<=angle<=90:raise ValueError('Invalid angle sample')
        angle=min(90.,angle+error)
        if angle>1 and vertical>.7 and volume>0:
            flow=.8*math.sin(math.radians(angle))**2*math.sqrt(volume/50)*vertical
            displaced_air = min(air, flow*dt)
            air -= displaced_air
            volume=max(0.,volume-(flow*dt-displaced_air))
    return initial-volume+initial_air-air
