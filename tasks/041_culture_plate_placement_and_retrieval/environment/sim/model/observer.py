"""Measure the culture-plate task from the composed stage and persistent PhysX contacts."""
import math
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from .stage import WARE, DISH, LID, DOOR, ROBOT
from .task_state import TaskState

G=ROBOT+"/Asset/Geometry/"
BASE=G+"base_link"
HOUSING="/World/Incubator/Asset/Body"
CHEVRON=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)],float)


def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def ranges(stage,body):
    """Collision-box envelopes in the body's own rest frame."""
    p=stage.GetPrimAtPath(body)
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','guide','proxy','render'],False,True)
    coll=[c for c in Usd.PrimRange(p) if c.HasAPI(UsdPhysics.CollisionAPI)]
    if not coll: coll=[c for c in Usd.PrimRange(p) if c.IsA(UsdGeom.Mesh)]
    out={}
    for c in coll:
        extent=cache.ComputeRelativeBound(c,p).ComputeAlignedRange()
        if not extent.IsEmpty(): out[str(c.GetPath())]=(np.array(extent.GetMin()),np.array(extent.GetMax()))
    if not out: raise ValueError("missing hardware geometry for "+body)
    return out


def merged(boxes):
    v=list(boxes)
    return np.min([b[0] for b in v],axis=0),np.max([b[1] for b in v],axis=0)


def center_and_half(boxes):
    a=np.asarray(list(boxes))
    return (a[:,0]+a[:,1])*.5,(a[:,1]-a[:,0])*.5


class DoorSweep:
    """Conservative 3-D SAT between actual link envelopes and swept door parts."""
    def __init__(self,stage):
        body=stage.GetPrimAtPath(HOUSING)
        joint=UsdPhysics.RevoluteJoint.Get(stage,"/World/Incubator/Asset/Joints/DoorHinge")
        world=UsdGeom.XformCache().GetLocalToWorldTransform(body)
        hinge=world.Transform(joint.GetLocalPos0Attr().Get())
        parts=ranges(stage,DOOR)
        lobes=[b for k,b in parts.items() if "/Cam" in k]
        regular=[b for k,b in parts.items() if "/Cam" not in k]
        if lobes: regular.append(merged(lobes))
        mid,half=center_and_half(regular)
        low=float(joint.GetLowerLimitAttr().Get()); high=float(joint.GetUpperLimitAttr().Get())
        angles=np.linspace(low,high,int(math.ceil((high-low)/2))+1)
        self.centers=[];self.bases=[];self.halves=[]
        # Largest travel from a sample to its neighboring half-step; padding
        # ensures every intermediate angle is contained by a tested box.
        reach=np.linalg.norm(np.abs(mid[:,:2])+half[:,:2],axis=1)
        pad=(2*np.sin(math.radians((angles[1]-angles[0])/4))*reach+.0005)
        housing=np.array(world.ExtractRotationMatrix()).T
        for angle in np.radians(angles):
            c,s=np.cos(angle),np.sin(angle)
            basis=housing @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
            self.centers.extend(np.asarray(hinge)+mid@basis.T)
            self.bases.extend([basis]*len(mid))
            self.halves.extend(half+np.column_stack((pad,pad,pad*0+.0005)))
        self.centers=np.asarray(self.centers);self.bases=np.asarray(self.bases);self.halves=np.asarray(self.halves)
        wh=np.einsum('nij,nj->ni',np.abs(self.bases),self.halves)
        self.lo=self.centers-wh; self.hi=self.centers+wh
        self.total_low=self.lo.min(axis=0);self.total_high=self.hi.max(axis=0)

    def overlap(self,center,A,half):
        # Broad phase in world axes followed by the 15 separating axes of OBBs.
        aw=np.abs(A)@half
        if np.any(center+aw<self.total_low) or np.any(center-aw>self.total_high): return False
        mask=np.all((self.hi>=center-aw)&(self.lo<=center+aw),axis=1)
        if not mask.any(): return False
        B=self.bases[mask]; bh=self.halves[mask];v=(self.centers[mask]-center)@A
        R=np.einsum('ji,njk->nik',A,B); ra=np.abs(R)+1e-9
        valid=np.all(np.abs(v)<=half+np.einsum('nij,nj->ni',ra,bh),axis=1)
        valid &= np.all(np.abs(np.einsum('ni,nij->nj',v,R)) <= bh+np.einsum('i,nij->nj',half,ra),axis=1)
        if not valid.any(): return False
        for i in range(3):
            k,l=(i+1)%3,(i+2)%3
            for j in range(3):
                u,w=(j+1)%3,(j+2)%3
                valid &= (np.abs(v[:,l]*R[:,k,j]-v[:,k]*R[:,l,j]) <=
                          half[k]*ra[:,l,j]+half[l]*ra[:,k,j]+bh[:,u]*ra[:,i,w]+bh[:,w]*ra[:,i,u])
                if not valid.any(): return False
        return bool(valid.any())


class Observer:
    def __init__(self,rt,cfg,carry_side):
        self.rt=rt
        self.state=TaskState(cfg,incubation_s=cfg["incubation_s"])
        self.sample=rt.stage.GetPrimAtPath("/World/P01").GetAttribute("task:sampleId")
        if self.sample.Get()!="P01": raise ValueError("initial stage must identify the dish as P01")
        self.sweep=DoorSweep(rt.stage)
        self.inverted_height = cfg["carrier_inverted_foot_height_m"]
        self.carry_side = carry_side
        self.door_side = "right" if carry_side == "left" else "left"
        jaw_sides = (self.carry_side,self.door_side)
        self.fingers={s:[G+s+'_gripper_finger_link'+str(i) for i in (1,2)] for s in jaw_sides}
        self.palm={s:G+s+'_gripper_link' for s in self.fingers}
        self.jaw_rest={}
        for s in self.fingers:
            j=[UsdPhysics.PrismaticJoint.Get(rt.stage,ROBOT+'/Asset/Physics/'+s+'_gripper_finger_joint'+str(i)) for i in (1,2)]
            self.jaw_rest[s]=abs(j[0].GetLocalPos0Attr().Get()[1]-j[1].GetLocalPos0Attr().Get()[1])
        arm=[G+self.carry_side+'_arm_link'+str(i) for i in range(1,7)]
        arm.append(G+self.carry_side+'_realsense_link')
        arm.extend([self.palm[self.carry_side], *self.fingers[self.carry_side]])
        self.envelopes={}
        for path in (WARE,*arm):
            boxes=ranges(rt.stage,path)
            self.envelopes[path]=center_and_half([merged(boxes.values())] if path == WARE else boxes.values())
        spec=rt.stage.GetPrimAtPath(HOUSING)
        self.housing_world=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(spec)).T
        joint=UsdPhysics.RevoluteJoint.Get(rt.stage,"/World/Incubator/Asset/Joints/DoorHinge")
        handle=ranges(rt.stage,DOOR)[DOOR+'/Collisions/HandleGrip']
        self.handle_bounds=handle
        self.front_y=float(joint.GetLocalPos0Attr().Get()[1])
        chamber=ranges(rt.stage,HOUSING)
        top=next(v for k,v in chamber.items() if k.endswith('/Head'))
        bottom=next(v for k,v in chamber.items() if k.endswith('/Floor'))
        back=next(v for k,v in chamber.items() if k.endswith('/Back'))
        self.chamber_lo=np.array((bottom[0][0],self.front_y,bottom[1][2]))
        self.chamber_hi=np.array((bottom[1][0],back[0][1],top[0][2]))
        self.last=None

    def snapshot(self):
        rt=self.rt
        poses={}
        def pose(path):
            if path not in poses:
                p,q=rt.pose(path);poses[path]=(np.asarray(p),rotation(q))
            return poses[path]
        def velocity(path):
            return rt.velocity(path)
        def near_normal(a,b,deg):
            return float(a[:,2]@b[:,2])>=math.cos(math.radians(deg))
        base,br=pose(BASE); bv,bw=velocity(BASE)
        if not np.isfinite(base).all() or not np.isfinite(br).all():
            raise RuntimeError('PhysX returned a non-finite R1 base pose')
        tray,tr=pose(WARE); tv,tw=velocity(WARE)
        dish,dr=pose(DISH); lid,lr=pose(LID)
        dv,_=velocity(DISH); lv,_=velocity(LID)
        _,door=pose(DOOR); _,dw=velocity(DOOR)
        hr=self.housing_world[:3,:3]; doorlocal=hr.T@door
        drel=tr.T@(dish-tray);lrel=dr.T@(lid-dish)
        # Dish and lid can briefly unload under acceleration while remaining
        # inside their physical seats. Support contacts are required at rest.
        dish_seated=(np.linalg.norm(drel[:2])<=.0024 and abs(drel[2]-.012)<=.0025 and near_normal(tr,dr,4))
        lid_seated=np.linalg.norm(lrel[:2])<=.0024 and -.0016<=lrel[2]<=.002 and near_normal(dr,lr,4)
        c=set()
        for a,b in rt.shape_contacts:
            for first,other in ((a,b),(b,a)):
                if first.startswith((WARE+'/Contact/Sole',WARE+'/Retainers/InvertedSole')):
                    if other.endswith('/Cabinet/Asset/Collision/Deck'): c.add('cabinet')
                    elif other.endswith('/Observation/Asset/Collision/Board'): c.add('observation')
                    elif '/Incubator/Asset/Body/' in other and '/INC_Shelf' in other: c.add('shelf')
                if first.startswith(WARE+'/Contact/') and (other.startswith('/World/Bench') or other=='/World/Floor' or (other.startswith('/World/Lab/') and ('/SM_Floor/' in other or '/SM_MOD_OpenPreparation_top/' in other))):
                    c.add('other_support')
                for side,token in ((self.carry_side,'ear'),(self.door_side,'handle')):
                    intended=(first.startswith(WARE+'/Contact/GripPad') or first==WARE+'/Contact/Ear') if token=='ear' else first==DOOR+'/Collisions/HandleGrip'
                    if not intended: continue
                    for i,finger in enumerate(self.fingers[side]):
                        if other.startswith(finger+'/G1Shell_'):
                            c.add(('carry_' if token=='ear' else 'door_')+('left_' if i==0 else 'right_')+token)
        def released(side):
            a,b=(pose(k)[0] for k in self.fingers[side])
            e=pose(self.palm[side])[1][:,1]
            return abs((a-b)@e)-self.jaw_rest[side] >= .029
        carry_open=released(self.carry_side) and not self.state.grasp_contacts<=c
        door_palm,door_palm_R=pose(self.palm[self.door_side])
        door_tcp=door_palm+door_palm_R@np.array([.077,0,0])
        door_open_grip = released(self.door_side)
        pivot,_=pose(DOOR)
        handle_tcp=door.T@(door_tcp-pivot)
        nearest=np.clip(handle_tcp,*self.handle_bounds)
        door_clear=np.linalg.norm(handle_tcp-nearest)>.05 and not c & {'door_left_handle','door_right_handle'}
        clearance={}
        for path,(local,half) in self.envelopes.items():
            pos,R=pose(path)
            clearance[path]=all(not self.sweep.overlap(a,R,h) for a,h in zip(pos+local@R.T,half))
        carry_clear=all(v for p,v in clearance.items() if p != WARE)
        if carry_open:
            tcp,R=pose(self.palm[self.carry_side])
            grasp_center=tcp+R@np.array([.077,0,0])
            ear=tray+tr@np.array([0,-.072,.014])
            carry_clear=carry_clear and np.linalg.norm(grasp_center-ear)>.045
        middle, half = (row[0] for row in self.envelopes[WARE])
        corners = tray + (middle+CHEVRON*half)@tr.T
        local_corners=(corners-self.housing_world[:3,3])@hr
        actors=rt.contacts
        contact=lambda a,b: tuple(sorted((a,b))) in actors
        snap={'t':rt.steps/rt.hz,'base_xyyaw':(base[0],base[1],math.atan2(br[1,0],br[0,0])),
            'base_door_contact':any(DOOR in pair and any(v.startswith((G+'base_link',G+'wheel_motor_',G+'steer_motor_')) for v in pair) for pair in actors),
            'base_speed':float(np.linalg.norm(bv[:2])),'base_yaw_rate':float(bw[2]),
            'tray_xyz':(tray + ([0,0,-self.inverted_height] if tr[2,2]<0 else 0)).tolist(), 'dish_up_z':float(dr[2,2]),'tray_tilt':math.acos(float(np.clip(abs(tr[2,2]),0,1))),
            'tray_yaw':math.atan2(tr[1,0],tr[0,0]),'tray_speed':float(np.linalg.norm(tv)),
            'tray_spin':float(np.linalg.norm(tw)),'dish_speed':float(np.linalg.norm(dv)),
            'lid_speed':float(np.linalg.norm(lv)),'door_deg':math.degrees(math.atan2(doorlocal[1,0],doorlocal[0,0])),
            'door_rate':(math.degrees(float(dw@hr[:,2])) if np.isfinite(dw).all() else math.inf),'tray_id':WARE,'dish_id':DISH+'#'+str(self.sample.Get()),
            'lid_id':LID,'dish_seated':bool(dish_seated),'lid_seated':bool(lid_seated),'contacts':c,
            'assembly_support_contact':(contact(WARE,DISH) or (tr[2,2]<0 and contact(WARE,LID))) and contact(LID,DISH),
            'carry_open':bool(carry_open),'door_open_grip':bool(door_open_grip),
            'carry_clear':bool(carry_clear),'door_clear':bool(door_clear),'tray_clear':clearance[WARE],
            'tray_out_of_chamber':bool(np.any(local_corners.max(axis=0)<self.chamber_lo-.001)
                                      or np.any(local_corners.min(axis=0)>self.chamber_hi+.001))}
        self.last=snap
        return snap

    def update(self):
        return self.state.update(self.snapshot())

