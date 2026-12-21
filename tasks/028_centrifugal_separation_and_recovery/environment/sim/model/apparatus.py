"""Assemble the original centrifuge, sample and material state from the frozen scene."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from pxr import UsdGeom, UsdPhysics

from . import instruments
from .material_state import MaterialState
from .material_visuals import TransferVisuals
from .motion import HOME, Kinematics, transform
from .process_model import ProcessModel

BASE = "/World/Experiment/"
NAMES = ("Tube1","Tube2")


class Apparatus:
    def __init__(self, stage, meta):
        self.stage, self.meta, self.fps = stage, meta, 24.
        self.frame_index, self.title = 0, "Centrifugal separation"
        self.kin = Kinematics(stage,meta["robot"])
        self.q = dict.fromkeys(("left","right"), HOME)
        self.opening = dict.fromkeys(self.q, .035)
        self.ops = {}
        cfg = meta["configuration"]["task"]
        self.process = ProcessModel(cfg["process"])
        self.flow = TransferVisuals(stage)
        rack = stage.GetPrimAtPath(BASE+"Rack")
        slots = list(rack.GetAttribute("rack:slotNames").Get())
        centers = list(rack.GetAttribute("rack:slotCenters").Get())
        self.homes = {}
        for name in NAMES:
            p = np.array(centers[slots.index(meta["tubes"][self.key(name)]["home_slot"])],float)
            p[2] = float(rack.GetAttribute("rack:baseTipSupportTopZ").Get())
            self.homes[name] = self.world(BASE+"Rack")@transform(p)
        self.tool = BASE+"PipettorSet/Pipettor"
        self.tool_home = self.world(self.tool)
        import json
        self.tool_profile = json.loads(stage.GetPrimAtPath(self.tool).GetAttribute("asset:toolProfileJson").Get())
        instruments.configure_volume_control(stage,self.tool,self.process.p["wash_volume_ml"])
        support = UsdPhysics.MassAPI(stage.GetPrimAtPath(BASE+"WeighingSupport"))
        instruments.set_display_mass(stage,BASE+"Balance",support.GetMassAttr().Get()*1000)
        self.update()
        self.fit_rotor()

        for relative in ("PipettorSet/TipRack","PipettorSet/SpareTip1","PipettorSet/SpareTip2",
                         "CleanTips","WorkingReservoirs","SampleBottle","WashBottle"):
            prim = stage.GetPrimAtPath(BASE+relative)
            if prim:
                prim.SetActive(False)
        self.prepare_material()
        c = cfg["layout"]["centrifuge"]
        root = self.world(BASE+"Centrifuge")
        self.set_world(BASE+"Centrifuge/Rotor",root@transform([0,.03,0],R.from_euler("z",c.get("rotor_angle_deg",0),degrees=True)))
        self.set_world(BASE+"Tube1",self.homes["Tube1"])
        self.set_world(BASE+"Tube2",self.rotor_seat(7))
        angle = c["initial_lid_angle_deg"]
        self.set_world(BASE+"Centrifuge/Lid",root@transform([0,.151,.202],R.from_euler("x",angle,degrees=True)))
        instruments.set_feedback(stage,BASE+"Centrifuge",locked=abs(angle)<=1.)
        program = self.process.p["centrifuge_program"]
        instruments.set_display(stage,BASE+"Centrifuge",program["speed_rpm"],program["hold_s"])
        waste_joint = stage.GetPrimAtPath(BASE+"WasteTube/ClosureJoint")
        if waste_joint:
            waste_joint.SetActive(False)
        self.material = MaterialState(stage,meta)
        self.material.apply(self.process)

    def fit_rotor(self):
        import json
        def vertices(path,relative):
            points = np.asarray(UsdGeom.Mesh(self.stage.GetPrimAtPath(path)).GetPointsAttr().Get())
            frame = np.linalg.inv(self.world(relative)) @ self.world(path)
            return points @ frame[:3,:3].T + frame[:3,3]
        slot = BASE+"Centrifuge/Rotor/Slot01"
        sleeve = vertices(slot+"/SM_Slot01_Sleeve/SM_Slot01_SleeveMesh",slot)
        radius = np.linalg.norm(sleeve[:,:2],axis=1)
        interfaces = self.stage.GetPrimAtPath(BASE+"Centrifuge").GetAttribute("lab:interfacesJson").Get()
        bore = json.loads(interfaces)["bore_diameter_m"]/2
        idx = int(np.argmin(radius))
        floor, small = float(sleeve[idx,2]),float(radius[idx])
        cone = float(sleeve[np.abs(radius-bore)<1e-6,2].min())
        tube = vertices(BASE+"Tube1/Body/SM_Tube035_Shell/SM_Tube035_Shell_Mesh",BASE+"Tube1")
        required = floor+np.maximum(np.linalg.norm(tube[:,:2],axis=1)-small,0)*(cone-floor)/(bore-small)
        lift = max(floor-float(tube[:,2].min()),float((required-tube[:,2]).max()))+.0001
        self.slot_geometry = {"seat_lift_m": lift}
        self.cap_travel = float(self.stage.GetPrimAtPath(BASE+"Tube1/Cap").GetAttribute("cap:threadPitchM").Get())*float(
            self.stage.GetPrimAtPath(BASE+"Tube1/Cap").GetAttribute("cap:engagedTurns").Get())

    def prepare_material(self):
        process = self.process
        tube = process.tubes["tube_1"]
        tube.contents.pellet_g += tube.contents.suspended_g
        tube.contents.suspended_g = 0.
        process.completed_runs.append(dict(round=1,prepared_initial_state=True,executed_in_episode=False))
        process.round_index = 1
        dose = float(process.p["wash_volume_ml"])
        removed = tube.contents.withdraw(dose)
        tube.removed_ml[0] = removed.carrier_ml
        wash = process.contents("wash_bottle").withdraw(dose)
        tube.contents.add(wash)
        tube.wash_added_ml = wash.carrier_ml
        process.initial_mass_g -= removed.mass_g
        process.initial_volume_ml -= removed.carrier_ml


    @property
    def time(self):
        native=getattr(self,'mechanics',None)
        return native.time if getattr(native,'ready',False) else self.frame_index/self.fps

    def world(self,path):
        if getattr(getattr(self,'mechanics',None),'ready',False):return self.mechanics.world(path)
        prim=self.stage.GetPrimAtPath(path)
        if not prim:raise ValueError('Missing object '+path)
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T

    def set_world(self,path,m):
        if getattr(getattr(self,'mechanics',None),'ready',False):raise RuntimeError('Runtime object pose writes are forbidden: '+path)
        from pxr import Gf
        prim=self.stage.GetPrimAtPath(path)
        parent=np.eye(4) if UsdGeom.Xformable(prim).GetResetXformStack() else np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())).T
        if path not in self.ops:
            xf=UsdGeom.Xformable(prim);reset=xf.GetResetXformStack();xf.ClearXformOpOrder();xf.SetResetXformStack(reset)
            self.ops[path]=xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'task')
        self.ops[path].Set(Gf.Matrix4d((np.linalg.inv(parent)@m).T.tolist()))

    def update(self):
        if getattr(getattr(self,'mechanics',None),'ready',False):return
        # Author robot HOME only during initial scene preparation.
        for side in self.q:
            for path,m in self.kin.frames(side,self.q[side],self.opening[side]).items():
                self.set_world(path,m)

    def rotor_seat(self,index):
        return self.world(BASE+'Centrifuge/Rotor/Slot'+str(index).zfill(2))@transform([0,0,self.slot_geometry['seat_lift_m']])

    def key(self,name):return 'tube_1' if name=='Tube1' else 'tube_2'

    def rack_pose(self,name,recovery=False):
        if not recovery:return self.homes[name].copy()
        rack=self.stage.GetPrimAtPath(BASE+'Rack')
        names=list(rack.GetAttribute('rack:slotNames').Get());centers=list(rack.GetAttribute('rack:slotCenters').Get())
        slot=self.meta['tubes'][self.key(name)]['recovery_slot']
        p=np.array(centers[names.index(slot)],float);p[2]=float(rack.GetAttribute('rack:baseTipSupportTopZ').Get())
        return self.world(BASE+'Rack')@transform(p)
