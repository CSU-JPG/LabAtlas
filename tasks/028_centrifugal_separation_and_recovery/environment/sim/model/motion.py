import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import UsdGeom, UsdPhysics

HOME = np.array([0.,-.4,0.,-1.8,0.,1.4,.785398])

def transform(p=(0.,0.,0.), rotation=None):
    m=np.eye(4);m[:3,3]=p
    if rotation is not None:m[:3,:3]=rotation.as_matrix() if isinstance(rotation,R) else rotation
    return m

def joint_frame(p,q):
    return transform(p,R.from_quat([*q.GetImaginary(),q.GetReal()]))


class Kinematics:
    def __init__(self,stage,metadata):
        self.stage,self.rm=stage,metadata
        cache=UsdGeom.XformCache()
        self.chains,self.bases,self.fixed,self.limits={},{},{},{}
        for side in ('left','right'):
            arm=metadata['arms'][side]
            self.bases[side]=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(arm['base']))).T
            chain,limits=[],[]
            for i in range(1,8):
                prim=stage.GetPrimAtPath(arm['joint_paths'].get(str(i),arm['joint_paths'].get(i)))
                joint=UsdPhysics.Joint(prim)
                chain.append((joint_frame(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get()),
                              np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get())),
                              str(joint.GetBody1Rel().GetTargets()[0])))
                limits.append(np.deg2rad([prim.GetAttribute('physics:lowerLimit').Get(),prim.GetAttribute('physics:upperLimit').Get()]))
            self.chains[side],self.limits[side]=chain,np.array(limits).T
            joint=UsdPhysics.Joint(stage.GetPrimAtPath(arm['root']+'/panda_link7/panda_hand_joint'))
            self.fixed[side]=joint_frame(joint.GetLocalPos0Attr().Get(),joint.GetLocalRot0Attr().Get())@np.linalg.inv(joint_frame(joint.GetLocalPos1Attr().Get(),joint.GetLocalRot1Attr().Get()))

    def frames(self,side,q,opening=.035):
        arm=self.rm['arms'][side];m=self.bases[side].copy();result={arm['base']:m.copy()}
        for angle,(a,b,child) in zip(q,self.chains[side]):
            c,s=np.cos(angle),np.sin(angle)
            turn=np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]],float)
            m=m@a@turn@b;result[child]=m.copy()
        hand=m@self.fixed[side];result[arm['hand']]=hand
        for key,sign in [('left_finger',1),('right_finger',-1)]:
            result[arm[key]]=hand@transform([0,sign*opening,.05839997])
        return result

    def hand(self,side,q):
        return self.frames(side,q)[self.rm['arms'][side]['hand']]
