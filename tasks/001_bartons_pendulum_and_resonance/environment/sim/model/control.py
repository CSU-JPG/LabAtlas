"""Position-drive the mounted Sharpa hand through a continuous pull and release."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from .kinematics import Marvin, PAD_OFFSET, ROBOT
from .apparatus import PATH

DTYPE = np.float32
INDEX = np.array([0],dtype=np.int32)


def easing(value):
    u=np.clip(value,0.,1.)
    return u**3*(10+u*(-15+6*u))


class MarvinControl:
    def __init__(self,stage,svi,cfg):
        self.config=cfg
        self.arms={side:Marvin(stage,side) for side in ("left","right")}
        self.right=self.arms["right"]
        self.marker_views={name:svi.create_rigid_body_view(PATH+"/"+name) for name in ("SameTag","ShortTag")}
        self.view=svi.create_articulation_view(ROBOT+"/root_joint")
        if self.view.count!=1 or self.view.max_dofs!=58:
            raise RuntimeError(f"Marvin should have one 58-DoF articulation; got {self.view.count}x{self.view.max_dofs}")
        self.names=list(self.view.shared_metatype.dof_names)
        self.indices={name:i for i,name in enumerate(self.names)}
        self.ready={side:np.asarray(cfg["robot"][side+"_home"]) for side in self.arms}
        self.command=np.zeros((1,len(self.names)),dtype=DTYPE)
        self.pad_views={side:{digit:svi.create_rigid_body_view(path) for digit,path in model.pad.items()}
                        for side,model in self.arms.items()}
        self.flange_views={side:svi.create_rigid_body_view(model.flange) for side,model in self.arms.items()}
        self.right_indices=[self.indices[n] for n in self.right.arm_names]
        self.closed,_=self.right.pinch(cfg["protocol"]["grasp_width_m"])
        self.open,_=self.right.pinch(.070,reference=self.closed)
        self.digits=list(self.closed)
        self.hand_indices=[self.indices["right_"+n] for n in self.digits]
        self.relaxed=np.array([.30 if k.endswith(("MCP_FE","PIP")) else .18 if k.endswith("DIP") else 0.
                               for k in self.digits])
        self.command[0,self.hand_indices]=self.relaxed
        for side, model in self.arms.items():
            for name,angle in zip(model.arm_names,self.ready[side]):
                self.command[0,self.indices[name]]=angle
        self.view.set_dof_positions(self.command,INDEX)
        self.view.set_dof_velocities(np.zeros_like(self.command),INDEX)
        self.drive()

    def drive(self):
        self.view.set_dof_position_targets(self.command,INDEX)

    def pads(self,side="right"):
        out=[]
        for digit,view in self.pad_views[side].items():
            pose=view.get_transforms()[0]
            out.append(pose[:3] + Rotation.from_quat(pose[3:]).apply(PAD_OFFSET[digit]))
        return np.asarray(out)

    def flange(self,side):
        return self.flange_views[side].get_transforms()[0]

