"""Collision-sensitive Cartesian waypoints resolved to one continuous joint spline."""
import numpy as np
from scipy.spatial.transform import Rotation

from .grasp import HORIZONTAL, finger_solids, grip_pose, hand_names

NORMAL = np.array([0.,-.832050294,.554700196])


class Motion:
    def __init__(self,model,cfg):
        self.model,self.cfg=model,cfg
        self.origin=np.asarray(cfg["environment"]["workspace_origin_m"])
        self.layout=cfg["layout"]
        self.cup_hand=self.pointing_hand("left")
        self.cup_rotation=Rotation.from_euler("y",-140.,degrees=True).as_matrix()@HORIZONTAL
        self.cup_tip=self.tip_for("left",self.cup_hand,self.cup_rotation,np.array([0.,-1,0.]))
        # The control panel's surface normal agrees with positive mount Z.
        self.dial_rotation=Rotation.from_rotvec(NORMAL*np.deg2rad(-120)).as_matrix()@Rotation.from_euler("x",56.31,degrees=True).as_matrix()
        self.point=self.pointing_hand("right")
        self.contact_tip=self.tip_for("right",self.point,self.dial_rotation,NORMAL)
        self.names={s:[j.name for j in model.arm(s)]+hand_names(model,s)
                    for s in ("left","right")}
        self.home={}
        self.idle={}
        for s,c,r,h,site in [
            ("left",self.cup_tip,self.cup_rotation,self.cup_hand,[-.195,.123,.350]),
            ("right",self.contact_tip,self.dial_rotation,self.point,[.185,.026,.222]),
        ]:
            wrist=grip_pose(c,r,self.origin+site)
            joints=self.solve(s,wrist)
            self.home[s]=wrist
            self.idle[s]=dict(zip(self.names[s][:7],joints))|h


    def pointing_hand(self,side):
        fingers={n:(.95 if n.endswith(("flex","pip","dip")) else 0.)
                 for n in hand_names(self.model,side)}
        for name in fingers:
            if "index_finger" in name:
                fingers[name]=.04 if not name.endswith("abd") else 0.
        return fingers


    def solve(self,side,target,seed=None):
        seeds=[seed] if seed is not None else [
            [-.832,-.723,.896,-1.309,.927,-.378,1.343],
            [.824,-.72,-.889,-1.309,2.189,.29,1.343],
            [-.349,.509,.217,-2.365,-1.515,.181,.302],
            [.349,.509,-.217,-2.365,1.515,.181,-.302],
            [0.,.68,0.,-1.6,0.,.68,0.],
            [0.,-.68,0.,-1.6,0.,.68,0.],
            [.7,.35,-.7,-1.52,.55,.7,-.05],
            [-.7,.35,.7,-1.52,-.55,.7,.05],
        ]
        answers=[self.model.solve(side,target,np.asarray(s)) for s in seeds]
        q,xyz,angle=min(answers,key=lambda x:x[1]+.12*x[2])
        if xyz>.006 or angle>.07:
            raise ValueError(f"{side} IK at {target[:3,3].round(4)}: {xyz*1000:.2f} mm / {angle:.3f} rad")
        return q


    def tip_for(self,side,hand,rotation,outward):
        points=[]
        for path,vertices in finger_solids(self.model,side,("index_finger",),include_pads=True,sampled=False):
            if path.endswith(("_distal","_tip_sensor_frame")):
                tf=self.model.fk(path,hand,self.model.flange(side))
                points.append(vertices@tf[:3,:3].T+tf[:3,3])
        tip=np.vstack(points)
        d=tip@rotation.T@outward
        return tip[d<=d.min()+.0004].mean(axis=0)


