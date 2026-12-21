"""Observe measured loop geometry and robot/fixture clearance in the live workcell."""

from math import tau

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from .robot import ARM, BASE, FINGERS, GRIPPER
from .scene import LAMP, WIRE


HAND = GRIPPER + "/body"


def world_boxes(positions, rotations, local_centers, local_extents):
    world = positions + np.einsum("nij,nj->ni", rotations, local_centers)
    spread = np.einsum("nij,nj->ni", np.abs(rotations), local_extents)
    return world-spread, world+spread


def box_separation(lower, upper, obstacles):
    # Bounding boxes in world space give a conservative closest clearance.
    gap = np.maximum(obstacles[None,:,0]-upper[:,None], lower[:,None]-obstacles[None,:,1])
    return np.linalg.norm(np.maximum(0.,gap), axis=-1)


def segment_box(origin, goal, bounds):
    d = np.asarray(goal) - origin
    near, far = 0., 1.
    for i,(low,high) in enumerate(zip(*bounds)):
        if abs(d[i])<1e-10:
            if not low <= origin[i] <= high:
                return None
        else:
            t0,t1 = sorted(((low-origin[i])/d[i],(high-origin[i])/d[i]))
            near,far = max(near,t0),min(far,t1)
    return (near,far) if near<=far else None


def readback_paths(stage):
    bodies = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(ARM))
              if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not all(x in bodies for x in [BASE,HAND,*FINGERS]):
        raise RuntimeError("Missing rigid iiwa14 or WSG50 prims")
    return sorted(set(bodies)) + [WIRE]


class Geometry:
    def __init__(self, stage, meta, paths, spec, video):
        self.paths = paths
        self.meta = meta
        self.spec = spec
        self.wire = paths.index(WIRE)
        self.hand = paths.index(HAND)
        self.fingers = [paths.index(x) for x in FINGERS]
        self.fixed = paths.index(BASE)
        self.loop = np.asarray(meta["loop"]["center_local_m"])
        self.ring_radius = meta["loop"]["loop_radius_m"]
        self.wire_radius = meta["loop"]["wire_radius_m"]
        angles = np.linspace(0,tau,16,endpoint=False)
        self.ring = self.loop + self.ring_radius*np.c_[np.cos(angles),np.sin(angles),np.zeros(len(angles))]
        self.wire_samples = np.r_[np.linspace([.0492,0,0],self.loop,30), self.ring]
        self.handle = np.asarray(meta["loop"]["handle_local_bounds_m"])
        self.wick = np.asarray(meta["wick_world_m"])
        outer_flame = UsdGeom.Mesh.Get(stage,LAMP+"/Flame/Outer")
        flame_to_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(outer_flame.GetPrim()))
        points = np.asarray(outer_flame.GetPointsAttr().Get())
        offsets = points @ flame_to_world[:3,:3] + flame_to_world[3,:3] - self.wick
        self.flame_heights,indices = np.unique(offsets[:,2],return_inverse=True)
        self.flame_radii = np.zeros_like(self.flame_heights)
        np.maximum.at(self.flame_radii,indices,np.linalg.norm(offsets[:,:2],axis=1))
        self.pane = np.asarray(meta["pane_bounds_m"])
        self.bench = np.asarray(meta["bench_bounds_m"])
        self.rest = np.asarray(meta["rack_center_m"])
        self.fixture_names = list(meta["fixture_bounds_m"])
        self.fixture = np.array(list(meta["fixture_bounds_m"].values()))
        self.obstacles = np.r_[self.fixture, self.bench[None]]
        self.obstacle_names = self.fixture_names + ["bench"]
        self.ranges = np.array([[cfg["xy_m"], [cfg["floor_m"],cfg["level_m"]],
                                 [cfg["rim_m"],cfg["inner_radius_m"]]] for cfg in meta["cups"].values()])
        self.cup_names = list(meta["cups"])
        camera = np.array(meta["right_camera_local_matrix"])
        self.eye = camera[3,:3]
        self.eye_axes = camera[:3,:3].T
        size = meta["cameras"].get("Right arm",{}).get("rect",[0,0,640,480])
        camera_spec = video["cameras"]["Right arm"]
        self.tan_half_x = camera_spec["horizontal_aperture_mm"] / (2*camera_spec["focal_length_mm"])
        self.tan_half_y = self.tan_half_x * size[-1]/size[-2]

        cache = UsdGeom.BBoxCache(0,["default","render","guide"],False,True)
        boxes = []
        for idx,path in enumerate(paths):
            body = stage.GetPrimAtPath(path)
            subtree = iter(Usd.PrimRange(body))
            next(subtree)
            for child in subtree:
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    subtree.PruneChildren()
                    continue
                if not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                box = cache.ComputeRelativeBound(child,body).ComputeAlignedRange()
                if not box.IsEmpty():
                    boxes.append((idx, np.asarray(box.GetMin()), np.asarray(box.GetMax())))
        self.body_indices = np.array([i for i,_,_ in boxes])
        lower,upper = (np.array([value[field] for value in boxes]) for field in (1,2))
        self.centers = (lower+upper)*.5
        self.extents = (upper-lower)*.5
        self.gripper_boxes = np.isin(self.body_indices,[self.hand,*self.fingers])
        self.robot_boxes = ~np.isin(self.body_indices,[self.wire,self.fixed])

    def observe(self, positions, quats, wire_velocity):
        rotations = Rotation.from_quat(quats).as_matrix()
        wire, rotate = positions[self.wire], rotations[self.wire]
        tip = wire + rotate @ self.loop
        ring = self.ring @ rotate.T + wire
        shaft = self.wire_samples @ rotate.T + wire
        handle_center = (self.handle[1]+self.handle[0])*.5
        handle_extent = (self.handle[1]-self.handle[0])*.5
        handle_bottom = (wire + rotate@handle_center - abs(rotate)@handle_extent)[2]

        radius = np.linalg.norm(ring[None,:,:2] - self.ranges[:,0,None,:],axis=-1)
        depths = self.ranges[:,1,1,None] - ring[None,:,2]
        valid = (radius <= self.ranges[:,2,1,None]-self.spec["cup_radius_margin_m"]) & (
            depths>=self.spec["min_wet_depth_m"]) & (ring[None,:,2]>self.ranges[:,1,0,None]+.001)
        fractions = np.mean(valid,axis=-1)
        arg = int(np.argmax(fractions))
        selected = self.cup_names[arg] if fractions[arg]>=.75 else None
        penetration = float(self.ranges[arg,1,1]-tip[2]) if selected else None
        rim_space = None
        for index,cup in enumerate(self.ranges):
            # Check the swept shaft through the portion inside the cup opening.
            use = ((shaft[:,2] >= cup[1,0]) & (shaft[:,2] <= cup[2,0]+.0006)
                   & (np.linalg.norm(shaft[:,:2]-cup[0],axis=-1)<.024))
            if np.any(use):
                margin = float(cup[2,1]-self.wire_radius-np.linalg.norm(shaft[use,:2]-cup[0],axis=-1).max())
                rim_space = margin if rim_space is None else min(rim_space,margin)

        flame = self.spec["flame"]
        ring_flame = ring - self.wick
        radial_flame = np.linalg.norm(ring_flame[:,:2],axis=1)
        a,b = flame["hot_annulus_radius_m"]
        c,d = flame["hot_z_above_wick_m"]
        height = ring_flame[:,2]
        outer_radius = np.interp(height,self.flame_heights,self.flame_radii,left=0.,right=0.)
        hot = (radial_flame>=a)&(radial_flame<=np.minimum(b,outer_radius))&(height>=c)&(height<=d)
        in_flame = bool(hot.mean()>=.75)

        indices = self.body_indices
        lower,upper = world_boxes(positions[indices],rotations[indices],self.centers,self.extents)
        gaps = box_separation(lower,upper,self.obstacles)
        arm_gaps = gaps[self.robot_boxes]
        gripper_gaps = gaps[self.gripper_boxes]
        wrist_clearance = dict(zip(self.obstacle_names,np.min(gripper_gaps,axis=0).tolist()))
        total_clearance = float(np.min(arm_gaps))
        rays = None
        if in_flame:
            rays = self.sight(positions[self.hand], rotations[self.hand], tip, lower, upper)

        return {
            "tip_m":tip.tolist(), "liquid":selected, "wet_fraction":float(fractions[arg]),
            "dip_depth_m":penetration, "shaft_rim_clearance_m":rim_space,
            "handle_dry":bool(selected is None or handle_bottom>=self.ranges[arg,1,1]+.001),
            "in_outer_flame":in_flame, "hot_loop_fraction":float(hot.mean()),
            "wire_lift_m":float(wire[2]-self.rest[2]),
            "wire_seat_error_m":float(np.linalg.norm(wire-self.rest)),
            "wire_speed_m_s":float(np.linalg.norm(wire_velocity[:3])),
            "gripper_clearance_m":wrist_clearance, "arm_clearance_m":total_clearance,
            "through_cobalt":rays,
        }

    def sight(self, hand, rotation, tip, lower, upper):
        origin = hand + rotation @ self.eye
        basis = rotation @ self.eye_axes
        # Rays toward the platinum loop and the flame body just above it.
        targets = [tip, tip+[.004,0,.008], tip+[-.004,0,.008],
                   tip+[0,0,.015], tip+[0,0,.022]]
        edges,occluded = [],[]
        blockers = np.r_[np.stack((lower[self.gripper_boxes],upper[self.gripper_boxes]),axis=1),
                         np.array([b for n,b in zip(self.fixture_names,self.fixture)
                                   if n.startswith("glass/") and not n.endswith("CobaltPane")])]
        for target in targets:
            sight = basis.T @ (target-origin)
            depth = -sight[2]
            slab = segment_box(origin,target,self.pane)
            if not slab or depth<=0 or abs(sight[0])>=self.tan_half_x*depth or abs(sight[1])>=self.tan_half_y*depth:
                continue
            if any(segment_box(origin,target,box) for box in blockers):
                occluded.append(target.tolist())
                continue
            hit = origin + np.mean(slab) * (target-origin)
            edges.append(min(hit[0]-self.pane[0,0], self.pane[1,0]-hit[0],
                             hit[2]-self.pane[0,2], self.pane[1,2]-hit[2]))
        return {"clear_rays":len(edges), "ray_count":len(targets), "minimum_edge_m":min(edges,default=None),
                "occluded_rays":len(occluded), "eye_m":origin.tolist(),
                "loop_ray_hits_plate":bool(segment_box(origin,tip,self.pane))}
