"""Two synchronized, continuous joint-drive paths for a contact-only procedure."""
import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import ARM_JOINTS, Arm, frame, transform

ROOT = "/World/DualArm"
TIP = (0, 0, .029)
POINT = {f"robot0_{finger}J{joint}": angle
         for finger in ("MF","RF","LF") for joint,angle in ((2,1.30),(1,1.05))}
POINT |= {"robot0_THJ4":-.38,"robot0_THJ3":.55,"robot0_THJ0":-.65}


class Controller:
    def __init__(self,stage,config):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.arms={side:Arm(stage,side) for side in ("right","left")}
        self.robot=Articulation(ROOT)
        if len(self.robot)!=1 or self.robot.num_dofs!=60:
            raise RuntimeError(f"Unexpected assembled robot: {len(self.robot)} roots / {self.robot.num_dofs} DOFs")
        self.parts={side:(RigidPrim(arm.digits["ff"]),RigidPrim(arm.palm_path))
                    for side,arm in self.arms.items()}
        self.dt=1/config["physics"]["hz"]
        self.paths=list(map(str,self.robot.dof_paths[0]))
        self.indices={side:[self.paths.index(arm.paths[name]) for name in ARM_JOINTS]
                      for side,arm in self.arms.items()}
        self.home=self.robot.get_dof_positions().numpy()[0].copy()
        for side in self.arms:
            expected=config["robot"][side+"_ready_arm_rad"]
            print("initial drive",side,self.home[self.indices[side]].round(5).tolist(),
                  "setup",expected,flush=True)
            self.home[self.indices[side]]=expected
        self.hands={side:arm.clip_hand(POINT) for side,arm in self.arms.items()}
        for side,arm in self.arms.items():
            for name,val in self.hands[side].items():
                self.home[self.paths.index(arm.paths[name])]=val
        self.robot.set_dof_positions(self.home[None])
        self.robot.set_dof_velocities(np.zeros_like(self.home)[None])
        self.robot.set_dof_position_targets(self.home[None])

    def positions(self):
        def point(view, offset=(0,0,0)):
            p,q=view.get_world_poses()
            return p.numpy()[0]+Rotation.from_quat(np.roll(q.numpy()[0],-1)).apply(offset)
        return np.array([point(view,TIP if i==0 else (0,0,0))
                         for side in ("right","left") for i,view in enumerate(self.parts[side])])

