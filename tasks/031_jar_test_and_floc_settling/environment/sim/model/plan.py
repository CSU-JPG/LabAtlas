"""Native standby posture from the frozen arm and cup geometry."""

import numpy as np
from scipy.spatial.transform import Rotation

from .clearance import Envelope
from .grasp import HORIZONTAL, grip_pose, pinch


class Planner:
    def __init__(self,stage,model,cfg):
        self.model,self.cfg=model,cfg
        self.origin=np.asarray(cfg["environment"]["workspace_origin_m"])
        self.rot=HORIZONTAL@np.diag([-1.,-1.,1.])
        self.pickup_yaw={"left":115.,"right":70.}
        self.home,self.home_q,self.grasps,self.idle_fingers={},{},{},{}
        self.pick_rotation={}
        self.pick_axis={}
        self.pick_height={}
        self.pick_hover={}
        self.envelope=Envelope(stage,model)
        seeds=(
            [-.832,-.723,.896,-1.309,.927,-.378,1.343],
            [.824,-.72,-.889,-1.309,2.189,.29,1.343],
        )
        for i,side in enumerate(("left","right")):
            down=Rotation.from_euler("z",self.pickup_yaw[side],degrees=True).as_matrix()
            floor=-.033 if side=="right" else None
            center,closed=pinch(self.model,side,.0151,opening=0.,axis=2,
                                avoid_solids=True,approach_floor=floor)
            _,opened=pinch(self.model,side,.025,opening=0.,fixed=(center,closed),axis=2,
                           avoid_solids=True,approach_floor=floor)
            grasp_z=cfg["layout"].get("left_pickup_height_m",.036) if side=="left" else .036
            self.pick_height[side]=grasp_z
            lower_grasp=side=="left" and grasp_z<.036
            self.pick_hover[side]=.008 if lower_grasp else 0.
            angles=(-12.,160.) if side=="left" else (12.,200.)
            self.pick_rotation[side]=Rotation.from_euler("zy",angles,degrees=True).as_matrix()@HORIZONTAL
            if side=="left":
                yaw=cfg["layout"].get("left_pickup_yaw_offset_deg",0.)
                pitch=cfg["layout"].get("left_pickup_pitch_offset_deg",0.)
                adjust=Rotation.from_euler("zy",(yaw,pitch),degrees=True).as_matrix()
                self.pick_rotation[side]=adjust@self.pick_rotation[side]
                lean=cfg["layout"].get("left_pickup_lean_deg",0.)
                self.pick_rotation[side]=Rotation.from_euler("x",lean,degrees=True).as_matrix()@self.pick_rotation[side]
                turn=cfg["layout"].get("left_pickup_turn_deg",0.)
                self.pick_rotation[side]=Rotation.from_euler("z",turn,degrees=True).as_matrix()@self.pick_rotation[side]
            self.pick_axis[side]=-self.pick_rotation[side][2] if side=="left" else 0
            carry,hold=pinch(self.model,side,.0151,opening=0.,axis=self.pick_axis[side],
                             avoid_solids=True,approach_floor=-grasp_z+(.009 if lower_grasp else .002),
                             include_pads=lower_grasp)
            _,wide=pinch(self.model,side,.030 if lower_grasp else .027,opening=0.,axis=self.pick_axis[side],
                         fixed=(carry,hold),avoid_solids=True,side_pickup_open=True,
                         approach_floor=-grasp_z+.009 if lower_grasp else None,
                         include_pads=lower_grasp,opening_top=.056-grasp_z if lower_grasp else .020)
            self.grasps[side]=carry,hold,wide
            self.idle_fingers[side]=opened
            source=self.origin+cfg["layout"]["dose_positions_m"][i]
            self.home[side]=grip_pose(center,down,source+[0,-.025,.106])
            self.home_q[side]=self.solve(side,self.home[side],np.asarray(seeds[i]))
            names=[j.name for j in self.model.arm(side)]
            gap=self.envelope.clearance(side,dict(zip(names,self.home_q[side],strict=True)))
            if gap[0]<cfg["robot"]["noncontact_clearance_m"]:
                raise ValueError(f"{side} standby clearance {gap}")


    def solve(self,side,target,seed,wrist_target=None):
        seeds=[np.asarray(seed)] if seed is not None else [
            np.array([-.349,.509,.217,-2.365,-1.515,.181,.302]),
            np.array([.349,.509,-.217,-2.365,1.515,.181,-.302]),
            np.array([0.,.68,0.,-1.6,0.,.68,0.]),
            np.array([0.,-.68,0.,-1.6,0.,.68,0.]),
            np.array([.7,.35,-.7,-1.52,.55,.7,-.05]),
            np.array([-.7,.35,.7,-1.52,-.55,.7,.05]),
        ]
        candidates=[self.model.solve(side,target,s,wrist_target) for s in seeds]
        q,err,angle=min(candidates,key=lambda v:v[1]+.12*v[2])
        if err>.0075 or angle>.072:
            raise ValueError(f"{side} IK target {target[:3,3]}: {err:.4f} m, {angle:.3f} rad")
        return q


    def rest(self,side):
        return dict(zip([j.name for j in self.model.arm(side)],self.home_q[side]))|self.idle_fingers[side]


