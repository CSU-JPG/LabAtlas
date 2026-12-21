"""Visible task instrument readouts, volume selector and engineering strokes."""
import math

from pxr import Usd,UsdGeom,UsdPhysics,Gf,PhysxSchema

SEGMENTS={0:'abcdef',1:'bc',2:'abdeg',3:'abcdg',4:'bcfg',5:'acdfg',6:'acdefg',7:'abc',8:'abcdefg',9:'abcdfg'}

HINGE=(0,.151,.202)

TASK_SLOTS=(1,7)

def set_display(stage,root,rpm,remaining_s):
 if not 0<=rpm<=4500 or remaining_s<0:raise ValueError('display outside supported range')
 values={'Speed':f'{int(round(rpm/100)):02d}','Time':f'{int(remaining_s//60):02d}{int(remaining_s%60):02d}'}
 for name,digits in values.items():
  for i,digit in enumerate(digits):
   for segment in 'abcdefg':
    imageable=UsdGeom.Imageable(stage.GetPrimAtPath(root+'/Base/Panel/SM_'+name+str(i)+'_'+segment))
    imageable.CreateVisibilityAttr().Set('inherited' if segment in SEGMENTS[int(digit)] else 'invisible')
 stage.GetPrimAtPath(root).GetAttribute('centrifuge:displayRpm').Set(float(rpm));stage.GetPrimAtPath(root).GetAttribute('centrifuge:displayRemainingS').Set(float(remaining_s))

def set_feedback(stage,root,*,locked=False,running=False,done=False,imbalance=False):
 from pxr import UsdShade
 material=UsdShade.Material.Get(stage,root+'/_materials/MAT_LCD')
 if material:
  for prim in Usd.PrimRange(material.GetPrim()):
   if prim.IsA(UsdShade.Shader):
    UsdShade.Shader(prim).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.16,.21,.22) if running else Gf.Vec3f(.012,.016,.017))
 for name,on in [('Lock',locked),('Run',running),('Done',done),('Imbalance',imbalance)]:
  for state in ['On','Off']:
   p=stage.GetPrimAtPath(root+'/Base/Panel/'+name+'/SM_Indicator_'+name+'_'+state)
   UsdGeom.Imageable(p).CreateVisibilityAttr().Set('inherited' if (state=='On')==bool(on) else 'invisible')
  stage.GetPrimAtPath(root).GetAttribute('centrifuge:'+name.lower()).Set(bool(on))

import math

from pxr import UsdGeom,Usd,Gf

SEGMENTS={0:'abcdef',1:'bc',2:'abdeg',3:'abcdg',4:'bcfg',5:'acdfg',6:'acdefg',7:'abc',8:'abcdefg',9:'abcdfg'}

TILT_RAD=math.atan(.14)

TARE_REST_M=(0,-.073-.027*math.cos(TILT_RAD)-.00035*math.sin(TILT_RAD),.040-.14*(.073-.015)+.00015-.027*math.sin(TILT_RAD)+.00035*math.cos(TILT_RAD))

TARE_OUTWARD_NORMAL=(0,-math.sin(TILT_RAD),math.cos(TILT_RAD))

def set_display_mass(stage,root,mass_g):
 if not math.isfinite(mass_g) or not -500<=mass_g<=500:raise ValueError('EHA500 display range is -500 to500g')
 digits=f'{mass_g:7.2f}'.replace('.','')
 for i,value in enumerate(digits):
  active='g' if value=='-' else '' if value==' ' else SEGMENTS[int(value)]
  for segment in 'abcdefg':
   prim=stage.GetPrimAtPath(f'{root}/Base/FrontPanel/Digit{i}_{segment}')
   if not prim:raise ValueError(f'Missing LCD segment {i}_{segment}')
   UsdGeom.Imageable(prim).CreateVisibilityAttr().Set('inherited' if segment in active else 'invisible')
 stage.GetPrimAtPath(root).GetAttribute('lab:displayMassG').Set(float(mass_g))

from pxr import UsdPhysics,UsdGeom

def set_pipettor_display(stage,root,ml):
 ml=float(ml)
 if not 1<=ml<=10 or abs(ml/.02-round(ml/.02))>1e-6:raise ValueError('Volume must be 1–10 mL in .02 mL increments')
 digits=f'{ml:05.2f}'.replace('.','')
 prims=[]
 for i,digit in enumerate(digits):
  for d in range(10):
   p=stage.GetPrimAtPath(f'{root}/Body/VolumeDisplay/Digit{i}_{d}')
   if not p:raise ValueError('Missing volume display glyph '+str(p.GetPath()))
   prims.append((p,str(d)==digit))
 for p,visible in prims:UsdGeom.Imageable(p).GetVisibilityAttr().Set('inherited' if visible else 'invisible')
 stage.GetPrimAtPath(root).GetAttribute('pipettor:settingMl').Set(ml);return ml
"""Task-local F2 selector and two-stop engineering interface.

F2 4642110: 1--10 mL, 0.02 mL increments; clockwise reduces selection.
Forward delivery: first stop, about 1 s pause, then second-stop blow-out.
Sources: https://www.thermofisher.com/order/catalog/product/4642110
https://www.thermofisher.com/TFS-Assets/LSG/manuals/D00182.pdf (printed p. 5)

Preserves the task's 12 mm full-dose travel and selected-volume chamber.
Additional 1 mm blow-out travel and selector angular pitch are engineering
visual choices, NOT manufacturer dimensions or liquid calibration. Authors
only the current task layer; does not save, start Kit, or validate contacts.
"""
import json
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


MIN_ML, MAX_ML, INCREMENT_ML = 1., 10., .02
BLOWOUT_EXTRA_M = .001
SELECTOR_DEGREES_PER_ML = 72.  # Estimated visual pitch.


def _setting(ml):
    ml = float(ml)
    if not math.isfinite(ml) or not MIN_ML <= ml <= MAX_ML or abs(ml-round(ml/INCREMENT_ML)*INCREMENT_ML) > 1e-6:
        raise ValueError('Volume must be 1--10 mL in 0.02 mL increments')
    return round(ml, 2)


def _task_target(stage):
    path = stage.GetEditTarget().GetLayer().realPath
    if '/assets/instruments/' in path:
        raise ValueError('Select a task/session edit layer; shared instruments must stay unchanged')


def stroke_spec(stage, root, setting_ml=None):
    prim = stage.GetPrimAtPath(root)
    if not prim:
        raise ValueError('Missing pipettor: '+root)
    profile = json.loads(prim.GetAttribute('asset:toolProfileJson').Get())
    ml = _setting(prim.GetAttribute('pipettor:settingMl').Get() if setting_ml is None else setting_ml)
    first = float(profile['joint_pressed_m'])
    if not math.isfinite(first) or first >= 0:
        raise ValueError('Expected a negative first-stop plunger displacement')
    extra = float(profile.get('blowout_extra_m', BLOWOUT_EXTRA_M))
    return {'setting_ml': ml, 'first_stop_m': first, 'second_stop_m': first-extra,
            'blowout_extra_m': extra, 'nominal_ml_per_m': ml/-first,
            'scope': 'Task nominal chamber; travel/pitch estimated; no fluid calibration'}


def nominal_chamber_ml(stage, root, displacement_m, setting_ml=None):
    """Match observations.py; blow-out never creates extra liquid."""
    spec = stroke_spec(stage, root, setting_ml)
    q = float(displacement_m)
    if not math.isfinite(q):
        raise ValueError('Nonfinite plunger displacement')
    return min(1., max(0., 1.-q/spec['first_stop_m']))*spec['setting_ml']


def _rotate_op(prim):
    xf = UsdGeom.Xformable(prim)
    for op in xf.GetOrderedXformOps():
        if op.GetOpName() == 'xformOp:rotateZ:volumeSelector':
            return op
    return xf.AddRotateZOp(opSuffix='volumeSelector')


def _button_index(stage, root):
    """Painted-style marker sized/placed from the actual cap."""
    plunger = stage.GetPrimAtPath(root+'/Plunger')
    cap = stage.GetPrimAtPath(root+'/Plunger/SM_PlungerButtonTop')
    if not plunger or not cap:
        raise ValueError('The F2 button geometry is missing')
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render']).ComputeRelativeBound(cap, plunger).ComputeAlignedRange()
    low, high = box.GetMin(), box.GetMax()
    radius = min((high[0]-low[0])/2., (high[1]-low[1])/2.)
    if not math.isfinite(radius) or not .003 < radius < .02:
        raise ValueError('Unexpected F2 button bounds')
    path = root+'/Plunger/VolumeControlIndex'
    index = UsdGeom.Xform.Define(stage, path).GetPrim()
    _rotate_op(index)
    material = UsdShade.Material.Define(stage, path+'/WhiteMark')
    shader = UsdShade.Shader.Define(stage, path+'/WhiteMark/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.92,.92,.92))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.45)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    mark = UsdGeom.Cube.Define(stage, path+'/TopMark')
    mark.CreateSizeAttr(1.)
    mark.CreateDisplayColorAttr([Gf.Vec3f(.92,.92,.92)])
    xf = UsdGeom.XformCommonAPI(mark)
    xf.SetTranslate(Gf.Vec3d(0., -radius*.65, high[2]+.000025))
    xf.SetScale(Gf.Vec3f(.0008, radius*.5, .00005))
    UsdShade.MaterialBindingAPI.Apply(mark.GetPrim()).Bind(material)
    index.SetCustomDataByKey('engineering_visual_index', True)


def configure_volume_control(stage, root, setting_ml=5.):
    """Complete task-local selector/second stop and return stroke_spec."""
    _task_target(stage)
    setting_ml = _setting(setting_ml)
    prim = stage.GetPrimAtPath(root)
    spec = stroke_spec(stage, root, setting_ml)
    joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(root+'/Physics/PlungerJoint'))
    if not joint:
        raise ValueError('Missing F2 plunger joint')
    for name in ('SM_PlungerButton', 'SM_PlungerButtonTop'):
        button = stage.GetPrimAtPath(root+'/Plunger/'+name)
        if not button:
            raise ValueError('Missing F2 button: '+name)
        _rotate_op(button)
    _button_index(stage, root)
    joint.GetLowerLimitAttr().Set(spec['second_stop_m'])
    profile = json.loads(prim.GetAttribute('asset:toolProfileJson').Get())
    profile.update(joint_first_stop_m=spec['first_stop_m'], joint_second_stop_m=spec['second_stop_m'],
                   blowout_extra_m=spec['blowout_extra_m'],
                   volume_control_model='Fixed 12 mm visual metering travel times selected volume; 1 mm engineering blow-out',
                   selector_degrees_per_ml=SELECTOR_DEGREES_PER_ML)
    prim.GetAttribute('asset:toolProfileJson').Set(json.dumps(profile))
    for name, value in (('firstStopM', spec['first_stop_m']), ('secondStopM', spec['second_stop_m'])):
        prim.CreateAttribute('pipettor:'+name, Sdf.ValueTypeNames.Double).Set(value)
    prim.CreateAttribute('pipettor:volumeControlScope', Sdf.ValueTypeNames.String).Set(spec['scope'])
    return set_volume(stage, root, setting_ml)


def set_volume(stage, root, ml, time=None):
    """Reuse actual glyphs and turn the button. time is an optional USD timecode."""
    _task_target(stage)
    ml = _setting(ml)
    tc = Usd.TimeCode.Default() if time is None else Usd.TimeCode(float(time))
    buttons = [stage.GetPrimAtPath(root+'/Plunger/'+name)
               for name in ('SM_PlungerButton', 'SM_PlungerButtonTop', 'VolumeControlIndex')]
    if not all(buttons):
        raise ValueError('Call configure_volume_control before set_volume')
    if time is None:
        set_pipettor_display(stage, root, ml)
    else:
        # Existing helper only writes defaults; use the same glyphs for samples.
        glyphs = []
        for i, digit in enumerate(f'{ml:05.2f}'.replace('.', '')):
            for d in range(10):
                p = stage.GetPrimAtPath(f'{root}/Body/VolumeDisplay/Digit{i}_{d}')
                if not p:
                    raise ValueError('Missing F2 volume display glyph')
                glyphs.append((p, str(d) == digit))
        for p, visible in glyphs:
            UsdGeom.Imageable(p).GetVisibilityAttr().Set('inherited' if visible else 'invisible', tc)
        stage.GetPrimAtPath(root).GetAttribute('pipettor:settingMl').Set(ml, tc)
    # From above, positive rotation is counterclockwise/increasing volume.
    for button in buttons:
        _rotate_op(button).Set((ml-MAX_ML)*SELECTOR_DEGREES_PER_ML, tc)
    return stroke_spec(stage, root, ml)


def adjustment_steps(start_ml, end_ml, steps=60):
    """Quantized settings including both endpoints for a visible adjustment."""
    start, end = _setting(start_ml), _setting(end_ml)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('steps must be a positive integer')
    return [round(round((start+(end-start)*i/steps)/INCREMENT_ML)*INCREMENT_ML, 2)
            for i in range(steps+1)]


def set_plunger_target(stage, root, displacement_m):
    """Author a drive target including blow-out; not a measured native action."""
    _task_target(stage)
    spec = stroke_spec(stage, root)
    q = float(displacement_m)
    if not math.isfinite(q) or not spec['second_stop_m'] <= q <= 0.:
        raise ValueError('Plunger target outside configured two-stop travel')
    joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(root+'/Physics/PlungerJoint'))
    if not joint or float(joint.GetLowerLimitAttr().Get()) > q+1e-8:
        raise ValueError('Call configure_volume_control before two-stop actuation')
    UsdPhysics.DriveAPI(joint.GetPrim(), 'linear').GetTargetPositionAttr().Set(q)
    return {'target_m': q, 'nominal_chamber_ml': nominal_chamber_ml(stage, root, q)}


class TubeClosure:
    """Idealized contact-engaged lead screw; no gripper attachment or object pose writes."""
    def __init__(self,a,name,pitch_m=.003,turns=1.5):
        import numpy as np
        from pxr import PhysxSchema
        from .motion import transform
        self.a=a;self.stage=a.stage;self.root='/World/Experiment/'+name
        self.body=self.root+'/Body';self.cap=self.root+'/Cap'
        self.carrier=self.root+'/PhysicalClosure/Carrier'
        self.travel=float(pitch_m*turns);self.full_angle=360.*turns
        self.phase=0.;self.previous_angle=0.;self.state='threaded';self.sealed=True
        self.history=[];self.closing=False;self.opening_reference=0.;self.slide_reference_m=0.;self.engagements=0
        self.stop_locked=False;self.stop_reference_angle=0.
        self.closed_z=float((np.linalg.inv(a.world(self.body))@a.world(self.cap))[2,3])
        legacy=self.stage.GetPrimAtPath(self.root+'/ClosureJoint')
        if legacy:legacy.SetActive(False)
        node=UsdGeom.Xform.Define(self.stage,self.carrier)
        a.set_world(self.carrier,a.world(self.cap))  # Preparation only, before physics starts.
        UsdPhysics.RigidBodyAPI.Apply(node.GetPrim())
        mass=UsdPhysics.MassAPI.Apply(node.GetPrim());mass.CreateMassAttr(.0001)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-8));mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        cap_prim=self.stage.GetPrimAtPath(self.cap);cap_mass=UsdPhysics.MassAPI(cap_prim)
        original=cap_prim.GetAttribute('task:closureOriginalMassKg')
        if not original or not original.HasAuthoredValueOpinion():
            original=cap_prim.CreateAttribute('task:closureOriginalMassKg',Sdf.ValueTypeNames.Double)
            original.Set(float(cap_mass.GetMassAttr().Get()))
        cap_mass.CreateMassAttr(float(original.Get())-.0001)
        native=PhysxSchema.PhysxRigidBodyAPI.Apply(node.GetPrim())
        native.CreateSolverPositionIterationCountAttr(64);native.CreateSolverVelocityIterationCountAttr(16)
        self.slide=UsdPhysics.PrismaticJoint.Define(self.stage,self.root+'/PhysicalClosure/Slide')
        self.slide.CreateAxisAttr('Z');self.slide.CreateBody0Rel().SetTargets([self.body]);self.slide.CreateBody1Rel().SetTargets([self.carrier])
        self.slide.CreateLocalPos0Attr(Gf.Vec3f(0,0,self.closed_z));self.slide.CreateLocalPos1Attr(Gf.Vec3f(0.))
        self.slide.CreateLowerLimitAttr(0.);self.slide.CreateUpperLimitAttr(self.travel)
        self.hinge=UsdPhysics.RevoluteJoint.Define(self.stage,self.root+'/PhysicalClosure/Turn')
        self.hinge.CreateAxisAttr('Z');self.hinge.CreateBody0Rel().SetTargets([self.carrier]);self.hinge.CreateBody1Rel().SetTargets([self.cap])
        self.hinge.CreateLocalPos0Attr(Gf.Vec3f(0.));self.hinge.CreateLocalPos1Attr(Gf.Vec3f(0.))
        # Capped zero-velocity damping approximates passive thread friction.
        # It resists rotation without supplying opening/closing position targets.
        damping=UsdPhysics.DriveAPI.Apply(self.hinge.GetPrim(),'angular')
        damping.CreateTypeAttr('force');damping.CreateStiffnessAttr(0.);damping.CreateDampingAttr(10.);damping.CreateMaxForceAttr(.003)
        self.screw=PhysxSchema.PhysxPhysicsRackAndPinionJoint.Define(self.stage,self.root+'/PhysicalClosure/LeadScrew')
        self.screw.CreateBody0Rel().SetTargets([self.cap]);self.screw.CreateBody1Rel().SetTargets([self.carrier])
        self.screw.CreateRatioAttr(-360./pitch_m)
        axis=Gf.Quatf(math.sqrt(.5),Gf.Vec3f(0.,-math.sqrt(.5),0.))
        self.screw.CreateLocalRot0Attr(axis);self.screw.CreateLocalRot1Attr(axis)
        self.screw.CreateHingeRel().SetTargets([self.hinge.GetPath()]);self.screw.CreatePrismaticRel().SetTargets([self.slide.GetPath()])
        self.hold=UsdPhysics.DriveAPI.Apply(self.slide.GetPrim(),'linear')
        self.hold.CreateTypeAttr('force');self.hold.CreateStiffnessAttr(0.);self.hold.CreateDampingAttr(.0001);self.hold.CreateMaxForceAttr(.001)
        self.filter=UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(self.body)).CreateFilteredPairsRel()
        self.filter.AddTarget(self.cap)  # The lead screw models this internal thread interface.
        self.lock_closed_stop(a)

    def lock_closed_stop(self,physics):
        import numpy as np
        from scipy.spatial.transform import Rotation
        body=physics.world(self.body);cap=physics.world(self.cap);carrier=physics.world(self.carrier)
        local=np.linalg.inv(body)@cap;relative=np.linalg.inv(cap)@carrier
        q=Rotation.from_matrix(relative[:3,:3]).as_quat()
        self.screw.GetJointEnabledAttr().Set(False)
        # Passive breakaway resistance at the seated seal prevents a light
        # off-centre pickup contact from freely unscrewing the cap.
        seal=UsdPhysics.DriveAPI(self.hinge.GetPrim(),'angular')
        # USD angular stiffness is torque/degree: 20 mN m at the 5-degree
        # release point. A passive elastic seal returns after incidental touch.
        seal.GetStiffnessAttr().Set(.004);seal.GetDampingAttr().Set(.00001)
        seal.GetMaxForceAttr().Set(.03);seal.CreateTargetPositionAttr(0.)
        self.hinge.GetLocalPos1Attr().Set(Gf.Vec3f(*relative[:3,3]))
        self.hinge.CreateLocalRot1Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
        self.hinge.CreateLowerLimitAttr(0.);self.hinge.CreateUpperLimitAttr(15.)
        travel=float((np.linalg.inv(body)@carrier)[2,3]-self.closed_z-self.slide_reference_m)
        self.slide.GetLowerLimitAttr().Set(travel);self.slide.GetUpperLimitAttr().Set(travel)
        self.stop_reference_angle=float(np.arctan2(local[1,0],local[0,0]));self.stop_locked=True

    def engage_screw(self,physics):
        import numpy as np
        from scipy.spatial.transform import Rotation
        body=physics.world(self.body);cap=physics.world(self.cap);carrier=physics.world(self.carrier)
        relative=np.linalg.inv(cap)@carrier;q=Rotation.from_matrix(relative[:3,:3]).as_quat()
        self.hinge.GetLocalPos1Attr().Set(Gf.Vec3f(*relative[:3,3]))
        self.hinge.CreateLocalRot1Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
        self.hold.GetStiffnessAttr().Set(0.);self.hold.GetDampingAttr().Set(.0001)
        running=UsdPhysics.DriveAPI(self.hinge.GetPrim(),'angular')
        running.GetStiffnessAttr().Set(0.);running.GetDampingAttr().Set(10.);running.GetMaxForceAttr().Set(.003)
        self.filter.AddTarget(self.cap)
        self.slide_reference_m=float((np.linalg.inv(body)@carrier)[2,3]-self.closed_z)
        self.slide.GetLocalPos0Attr().Set(Gf.Vec3f(0.,0.,self.closed_z+self.slide_reference_m))
        self.slide.GetLowerLimitAttr().Set(-self.slide_reference_m-.0002)
        self.slide.GetUpperLimitAttr().Set(self.travel-self.slide_reference_m+.0002)
        self.hold.CreateTargetPositionAttr(0.)
        self.screw.GetJointEnabledAttr().Set(False);self.engagements+=1
        self.screw=PhysxSchema.PhysxPhysicsRackAndPinionJoint.Define(self.stage,self.root+'/PhysicalClosure/LeadScrew'+str(self.engagements))
        self.screw.CreateBody0Rel().SetTargets([self.cap]);self.screw.CreateBody1Rel().SetTargets([self.carrier])
        self.screw.CreateRatioAttr(-self.full_angle/self.travel)
        axis=Gf.Quatf(math.sqrt(.5),Gf.Vec3f(0.,-math.sqrt(.5),0.))
        self.screw.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3]))*axis);self.screw.CreateLocalRot1Attr(axis)
        self.screw.CreateHingeRel().SetTargets([self.hinge.GetPath()]);self.screw.CreatePrismaticRel().SetTargets([self.slide.GetPath()])
        self.hinge.CreateLowerLimitAttr(-float('inf'));self.hinge.CreateUpperLimitAttr(float('inf'))
        self.hinge.GetJointEnabledAttr().Set(True)

    def observe(self,physics):
        import numpy as np
        from scipy.spatial.transform import Rotation
        body=physics.world(self.body);cap=physics.world(self.cap)
        local=np.linalg.inv(body)@cap
        angle=float(np.arctan2(local[1,0],local[0,0]))
        delta=float((angle-self.previous_angle+np.pi)%(2*np.pi)-np.pi)
        self.previous_angle=angle;axial=float(local[2,3]-self.closed_z)
        if self.stop_locked:
            opening=float((angle-self.stop_reference_angle+np.pi)%(2*np.pi)-np.pi)
            self.sealed=abs(axial)<.0004
            contacted=any(physics.contact(self.cap,arm[key],recent=True)['samples']
                          for arm in physics.a.meta['robot']['arms'].values() for key in ('left_finger','right_finger'))
            if opening<math.radians(5.) or not contacted:return
            self.stop_locked=False;self.sealed=False;self.phase=math.degrees(opening);delta=0.
            self.engage_screw(physics)
            physics.records.append(dict(component='CapUnlock',tube=self.root.rsplit('/',1)[-1],
                native_joint_limit_release=True,opening_angle_deg=math.degrees(opening),seconds=physics.time))
        if self.state=='threaded':
            self.phase+=math.degrees(delta)
            self.sealed=abs(axial)<.0004 and abs(self.phase)<3.
            if self.phase>5.:self.sealed=False
            if self.phase>=self.full_angle-2. and axial>=self.travel-.00015 and (not self.closing or self.phase>self.full_angle+10.):
                if not self.closing:self.history.append(dict(opened=True,angle_rad=math.radians(self.phase),axial_m=axial,seconds=physics.time))
                self.closing=False
                self.screw.GetJointEnabledAttr().Set(False)
                self.slide.GetUpperLimitAttr().Set(.02)
                self.state='guide';self.sealed=False
            elif self.closing and self.sealed:
                self.history.append(dict(opened=False,angle_rad=math.radians(self.phase-self.full_angle),axial_m=axial-self.travel,seconds=physics.time))
                self.closing=False;self.lock_closed_stop(physics)
        elif self.state=='guide':
            if axial>.012:
                self.hinge.GetJointEnabledAttr().Set(False)
                self.filter.RemoveTarget(self.cap)
                self.hold.GetStiffnessAttr().Set(50.);self.hold.GetDampingAttr().Set(.01);self.hold.CreateTargetPositionAttr(self.travel-self.slide_reference_m)
                self.state='free'
        # The native screw represents the hidden thread flanks. The shell
        # colliders have clearance here, so their contact cannot detect entry.
        # Capture measured coaxial lead-in before the hand may release to regrasp.
        # Passive thread friction supports the cap; clockwise torque then lowers it.
        elif (np.linalg.norm(local[:2,3])<.0007 and abs(axial-self.travel)<.0003
              and local[2,2]>math.cos(math.radians(.5))):
            self.engage_screw(physics)
            self.phase=self.full_angle;self.closing=True;self.state='threaded'
