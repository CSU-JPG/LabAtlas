"""Measured poses, finger contacts and rigid object-to-hand grasp transforms."""
import numpy as np
from scipy.spatial.transform import Rotation
import omni.physx
from pxr import PhysicsSchemaTools
def array(x):return np.asarray(x.numpy() if hasattr(x,'numpy') else x,dtype=float)
def quat(r):return np.roll(r.as_quat(),1)
def pose(body):
    p,q=body.get_world_poses()
    return array(p).reshape(-1,3)[0],Rotation.from_quat(np.roll(array(q).reshape(-1,4)[0],-1))
def under(p,root):return p==root or p.startswith(root+'/')
def grasp_transform(body,hand):
    p,r=pose(body);hp,hr=pose(hand)
    return {'hand_local_m':r.inv().apply(hp-p),'hand_relative_rotation':r.inv()*hr}
def hand_goal(g,p,r):return np.asarray(p)+r.apply(g['hand_local_m']),r*g['hand_relative_rotation']
class Contacts:
    def __init__(self,r):
        self.r=r;self.last={};self.errors=[];self.max_impulse=0.
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._on)
    def _on(self,headers,data):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=[str(PhysicsSchemaTools.intToSdfPath(getattr(h,k))) for k in ['actor0','actor1']]
                impulse=sum(float(np.linalg.norm(data[j].impulse)) for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
                if impulse>1e-10:self.last[(a,b)]=self.r.steps/240.
                self.max_impulse=max(self.max_impulse,impulse)
        except Exception as exc:self.errors.append(repr(exc))
    def bilateral(self,name,side,recent=.10):
        root=self.r.meta['objects'][name]['root'];arm=self.r.meta['robot']['arms'][side];now=self.r.steps/240.
        return all(any(t>=now-recent and ((under(a,root) and under(b,arm[f])) or (under(b,root) and under(a,arm[f]))) for (a,b),t in self.last.items()) for f in ['left_finger','right_finger'])
    def close(self):self.subscription=None
def slanted_grasp():
    y=np.array([1.,0,0]);z=np.array([0.,np.sqrt(.5),-np.sqrt(.5)])
    return Rotation.from_matrix(np.column_stack([np.cross(y,z),y,z]))
