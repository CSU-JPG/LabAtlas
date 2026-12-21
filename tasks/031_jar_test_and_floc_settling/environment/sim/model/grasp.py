"""Fit opposed fingertip targets in the authored Wuji pad frames."""
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd, UsdGeom, UsdPhysics
from .kinematics import matrix
from .robot import HANDS
from .kinematics import pose

FINGERS = ("thumb","index_finger","middle_finger","ring_finger","pinky")
HORIZONTAL = np.array([[0,-1,0],[0,0,-1],[1,0,0]],dtype=float)


def hand_names(model,side):
    return sorted(n for n in model.joints if n.startswith(side[0]+"_"))


def digit_state(model,side,name,angles):
    sign=-1 if side=="left" else 1
    m=model.digit(side,name,angles)
    p=m[:3,:3]@np.array([0,sign*(.0105 if name=="thumb" else .0088),-.016])+m[:3,3]
    return p,sign*m[:3,1]


def finger_solids(model,side,fingers,wrist=False,include_pads=False,sampled=True):
    cache=UsdGeom.XformCache()
    shapes=[]
    hand=model.stage.GetPrimAtPath(HANDS[side])
    for body in hand.GetChildren():
        name=body.GetName()
        is_finger=any(name.startswith(side[0]+"_"+f+"_") for f in fingers)
        is_wrist=wrist and name in {side[0]+suffix for suffix in ("_mount","_wrist","_palm")}
        if not (is_finger or is_wrist):
            continue
        if not body.HasAPI(UsdPhysics.RigidBodyAPI) or ("_tip_sensor_frame" in name and not include_pads):
            continue
        inverse=cache.GetLocalToWorldTransform(body).GetInverse()
        for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI):
                points=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(),dtype=float)
                # Preserve circumferential detail in the local bevelled-link mesh.
                if sampled:
                    points=points[::max(1,len(points)//54)]
                offset=matrix(cache.GetLocalToWorldTransform(p)*inverse)
                world=points@offset[:3,:3].T+offset[:3,3]
                shapes.append((str(body.GetPath()),world))
    return shapes


def pinch(model,side,radius,spherical=False,opening=.001,fixed=None,axis=0,
          avoid_solids=False,approach_floor=None,side_pickup_open=False,finger_count=None,
          include_pads=False,opening_top=.020):
    """Fit a cup whose upright axis is mount +X, or a spherical rod knob."""
    if finger_count is None:
        finger_count=2 if spherical else 3
    use=FINGERS[:finger_count]
    names=[n for n in hand_names(model,side) if any("_"+f+"_" in n for f in use)]
    lo=np.array([model.joints[n].lower+.035 for n in names])
    hi=np.array([model.joints[n].upper-.035 for n in names])
    sign=-1 if side=="left" else 1
    refs=sign*np.array([[0,-1,0],[0,.87,.5],[0,.87,-.5]])
    axis_vector=np.eye(3)[axis] if np.isscalar(axis) else np.asarray(axis)
    if np.isscalar(axis) and axis==2:
        refs=np.array([[.93,-sign*.37,0],[-.22,sign*.976,0],[-.98,sign*.2,0]])
    elif not np.isscalar(axis):
        refs-=np.outer(refs@axis_vector,axis_vector)
        refs/=np.linalg.norm(refs,axis=1,keepdims=True)
    center0=np.array([.038,sign*.035,-.133])
    geometry=finger_solids(model,side,use,include_pads=include_pads) if avoid_solids else []
    seed=np.array([.62 if "_cmc_abd" in n else -.48 if "_cmc_flex" in n else
                   -.56 if "_thumb_ip" in n else .86 if "_thumb_mcp" in n else
                   0. if n.endswith("abd") else .51 for n in names])
    best=None
    deltas=([- .018,0.,-.015],[0,0,0],[.007,sign*.012,.016],[-.012,sign*.02,-.02])
    if fixed is not None:
        center0,previous=fixed
        seed=np.array([previous[n] for n in names])
        deltas=([0,0,0],)
    for adjust in deltas:
        def residual(u):
            center,angles=u[:3],dict(zip(names,u[3:]))
            values=[]
            for idx,f in enumerate(use):
                p,normal=digit_state(model,side,f,angles)
                delta=p-center
                if not spherical:
                    if np.isscalar(axis):
                        values.append(max(0.,abs(delta[axis])-.010)*54)
                        delta[axis]=0.
                    else:
                        axial=float(delta@axis_vector)
                        values.append(max(0.,abs(axial)-.010)*54)
                        delta-=axial*axis_vector
                enter=delta/(np.linalg.norm(delta)+1e-9)
                values.append((np.linalg.norm(delta)-radius-opening)*100)
                values.extend(.44*(normal+enter))
                values.extend(.21*(enter-refs[idx]))
            if geometry:
                for path,points in geometry:
                    tf=model.fk(path,angles,model.flange(side))
                    pts=points@tf[:3,:3].T+tf[:3,3]-center
                    if np.isscalar(axis):
                        z=pts[:,axis]
                        radial=np.linalg.norm(np.delete(pts,axis,axis=1),axis=1)
                    else:
                        z=pts@axis_vector
                        radial=np.linalg.norm(pts-np.outer(z,axis_vector),axis=1)
                    in_height=np.clip((z+.035)/.006,0,1)*np.clip((.022-z)/.005,0,1)
                    safe=.0176 if radius<.019 else .0200
                    if side_pickup_open:
                        # The inverted side pinch lowers the open fingers past the lip.
                        in_height=np.clip((z+opening_top)/.005,0.,1.)
                        safe=.0200
                    hit=np.maximum(safe-radial,0.)*in_height
                    if "_tip_sensor_frame" not in path or side_pickup_open:
                        values.append((420 if side_pickup_open else 180)*np.max(hit))
                    if approach_floor is not None:
                        height=z if np.isscalar(axis) else -z
                        values.append(320*max(0.,approach_floor-height.min()))
                values.extend((center-center0)*[5,4,5])
            else:
                values.extend((center-center0)*[8,5,10])
            values.extend(.025*(u[3:]-seed))
            return np.asarray(values)
        c0=np.array([-.005,-.07,-.196]) if fixed is None else center0-.000001
        c1=np.array([.071,.07,-.08]) if fixed is None else center0+.000001
        answer=least_squares(residual,np.r_[center0+adjust,np.clip(seed,lo,hi)],
                             bounds=(np.r_[c0,lo],np.r_[c1,hi]),
                             max_nfev=160)
        score=np.linalg.norm(answer.fun)
        if best is None or score<best[0]:
            best=score,answer.x
    _, best=best
    folded={"mcp_flex":1.05,"pip":1.36,"dip":.78}
    angles={name:(next((v for k,v in folded.items() if name.endswith(k)),0.)
                  if any("_"+f+"_" in name for f in FINGERS[len(use):]) else 0.)
            for name in hand_names(model,side)}
    angles.update(zip(names,best[3:]))
    return best[:3],angles


def grip_pose(center,rotation,grip_position):
    return pose(grip_position-rotation@center,rotation)
