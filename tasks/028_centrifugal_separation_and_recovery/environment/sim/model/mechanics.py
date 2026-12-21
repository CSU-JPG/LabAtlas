"""Native articulated robot, contact-driven apparatus and agent action/state boundary."""
import math,time
import numpy as np
import omni.usd,omni.physx,omni.timeline
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,PhysicsSchemaTools,Gf,UsdShade,Sdf
from scipy.spatial.transform import Rotation as R
from .motion import transform
from . import robot,instruments
BASE='/World/Experiment/'

class Mechanics:
    def __init__(self,a):
        self.a=a;self.stage=a.stage;self.time=0.;self.dt=1/float(a.meta['configuration']['task']['physics']['default_hz']);self.high_resolution=False;self.ready=False
        self.tool=a.tool;self.tip=a.tool+'/Tip';a.active_tip=self.tip;a.discarded_tips=[]
        self.contacts={};self.button_contacts={};self.frame_contacts={};self.records=[];self.unexpected_lid_contacts=[];self.unintended_contacts=[]
        self.lid_actuating=False;self.performance={'target_s':0.,'physics_s':0.,'readback_s':0.,'frames':0}
        self.px=omni.physx.get_physx_interface();self.sim=omni.physx.get_physx_simulation_interface()
        self.original=UsdGeom.XformCache();self.local_cache={};self.transforms={};self.views={}
        self.relative={p:np.linalg.inv(a.world(self.tool))@a.world(p) for p in (self.tool+'/Body',self.tool+'/Plunger',self.tool+'/Ejector',self.tip)}
        self.fitted_tip=self.tip;self.fitted_relative=self.relative[self.tip].copy();self.tip_releases={};self.tip_sleeve_axial_peak={}
        self.aliases={}
        for root,body in [(BASE+'Tube1',BASE+'Tube1/Body'),(BASE+'Tube2',BASE+'Tube2/Body'),(self.tool,self.tool+'/Body')]:
            self.aliases[root]=(body,np.linalg.inv(a.world(body))@a.world(root))
        self.rest={p:a.world(p) for p in (BASE+'Centrifuge/StartStopButton',BASE+'Centrifuge/OpenButton',BASE+'Balance/TareButton')}
        self.tip_parameters=a.meta['configuration']['task']['physics']['tip_press_fit']
        self._prepare(a)
        a.mechanics=self

    def _compact_tube_tips(self):
        # The solid rounded tip is convex. Its 193 tetrahedra have the same
        # volume as this single hull (relative difference 1.3e-7); keeping
        # hundreds of internal facets creates redundant contact manifolds.
        from scipy.spatial import ConvexHull
        cache=UsdGeom.XformCache()
        for name in ('Tube1','Tube2','WasteTube'):
            path=BASE+name+'/Body/Colliders/Tip'
            parent=self.stage.GetPrimAtPath(path)
            if not parent or self.stage.GetPrimAtPath(path+'/SolidTip'):continue
            ref=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(parent)).T)
            originals=[];cloud=[]
            for prim in Usd.PrimRange(parent):
                if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
                pose=ref@np.asarray(cache.GetLocalToWorldTransform(prim)).T
                points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                cloud.append(points@pose[:3,:3].T+pose[:3,3]);originals.append(prim)
            if not cloud:continue
            points=np.concatenate(cloud);hull=ConvexHull(points)
            mesh=UsdGeom.Mesh.Define(self.stage,path+'/SolidTip')
            mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
            mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
            mesh.CreateFaceVertexIndicesAttr(hull.simplices.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateVisibilityAttr('invisible')
            prim=mesh.GetPrim();UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
            cook=PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim)
            cook.CreateHullVertexLimitAttr(256);cook.CreateMinThicknessAttr(1e-6)
            offsets=PhysxSchema.PhysxCollisionAPI.Apply(prim)
            offsets.CreateContactOffsetAttr(.00002);offsets.CreateRestOffsetAttr(0.)
            for prim in originals:UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    def _press_fit(self,path,tip,pos0,rot0,pos1,rot1):
        # Passive axial friction: compression seats against a hard stop, while
        # withdrawal must overcome 12 N. Radial loads do not eject a seated tip.
        joint=UsdPhysics.PrismaticJoint.Define(self.stage,path)
        joint.CreateJointEnabledAttr(False)
        with Sdf.ChangeBlock():
            joint.CreateBody0Rel().SetTargets([self.tool+'/Body']);joint.CreateBody1Rel().SetTargets([tip])
            joint.CreateLocalPos0Attr(pos0);joint.CreateLocalRot0Attr(rot0)
            joint.CreateLocalPos1Attr(pos1);joint.CreateLocalRot1Attr(rot1)
            joint.CreateAxisAttr('Z');joint.CreateLowerLimitAttr(-float(self.tip_parameters['guide_extension_limit_m']));joint.CreateUpperLimitAttr(0.)
            joint.CreateCollisionEnabledAttr(False);joint.CreateExcludeFromArticulationAttr(True)
            joint.CreateBreakForceAttr(float('inf'));joint.CreateBreakTorqueAttr(float('inf'))
            drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
            drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(float(self.tip_parameters['axial_stiffness_n_m']))
            drive.CreateDampingAttr(float(self.tip_parameters['axial_damping_n_s_m']));drive.CreateTargetPositionAttr(0.);drive.CreateTargetVelocityAttr(0.);drive.CreateMaxForceAttr(float(self.tip_parameters['maximum_resistance_n']))
            joint.CreateJointEnabledAttr(True)
        return joint

    def _prepare(self,a):
        self._compact_tube_tips()
        robot.prepare_native_execution(self.stage,a.meta['robot'])
        # Movable task items remain dynamic; installed apparatus and the laboratory are fixtures.
        movable=(BASE+'Tube1/',BASE+'Tube2/',BASE+'CleanTips/',BASE+'WorkingReservoirs/Wash/',
                 BASE+'WasteTube/',BASE+'WeighingSupport',self.tool+'/',BASE+'TipDisposal/')
        actuator_names={'Lid','StartStopButton','OpenButton','TareButton','SelectButton','PulseButton','ParameterKnob'}
        for prim in list(self.stage.Traverse()):
            path=str(prim.GetPath())
            if path.startswith(BASE) and prim.HasAPI(UsdPhysics.CollisionAPI):
                # Existing fine contact/rest offsets require their applied schema.
                PhysxSchema.PhysxCollisionAPI.Apply(prim)
                if prim.IsA(UsdGeom.Mesh) and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()=='convexHull':
                    # The default 1 mm minimum thickness changes sub-mm tip
                    # and glass-foot hulls. Preserve their actual dimensions.
                    PhysxSchema.PhysxConvexHullCollisionAPI.Apply(prim).CreateMinThicknessAttr(1e-6)
            if path.startswith('/World/Laboratory/') and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)  # Fixed room geometry keeps its collision shapes.
            elif prim.HasAPI(UsdPhysics.RigidBodyAPI) and not path.startswith(a.meta['robot']['root']+'/'):
                used=not path.startswith((BASE+'SampleBottle/',BASE+'WashBottle/',BASE+'WorkingReservoirs/Sample/'))
                dynamic=path.startswith(movable) or prim.GetName() in actuator_names
                rb=UsdPhysics.RigidBodyAPI(prim);rb.CreateRigidBodyEnabledAttr(used);rb.CreateKinematicEnabledAttr(not dynamic)
                native=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                native.CreateEnableCCDAttr(dynamic);native.CreateSolverPositionIterationCountAttr(64);native.CreateSolverVelocityIterationCountAttr(16)
                if path in (BASE+'WeighingSupport',BASE+'Tube1/Body'):native.CreateSleepThresholdAttr(0.)
                reports=path in (BASE+'WeighingSupport',BASE+'Tube1/Body',BASE+'Tube1/Cap',self.tool+'/Body',self.tool+'/Plunger',self.tool+'/Ejector') or path.startswith(BASE+'CleanTips/') or path==self.tip
                if used and reports:PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                elif prim.HasAPI(PhysxSchema.PhysxContactReportAPI):prim.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
            if prim.IsA(UsdPhysics.Joint) and path.startswith(BASE):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(prim.GetName() not in ('RotorJoint','ClosureJoint'))
        self.closures={name:instruments.TubeClosure(a,name) for name in ('Tube1','Tube2')}
        for prim in self.stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                px=PhysxSchema.PhysxSceneAPI.Apply(prim);px.CreateTimeStepsPerSecondAttr(round(1/self.dt));px.CreateEnableCCDAttr(True);px.CreateSolverTypeAttr('TGS');px.CreateEnableExternalForcesEveryIterationAttr(True)
        for name,angle in (('LidJoint',-95.),('FlapJoint',-110.)):
            prim=next(p for p in self.stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName()==name)
            state=PhysxSchema.JointStateAPI.Apply(prim,'angular');state.CreatePositionAttr(angle);state.CreateVelocityAttr(0.)
            drive=UsdPhysics.DriveAPI.Apply(prim,'angular');drive.CreateTargetPositionAttr(angle)
            if name=='LidJoint':drive.CreateStiffnessAttr(math.radians(.25));drive.CreateDampingAttr(math.radians(1.))
        self.joints={p.GetName():p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint) and str(p.GetPath()).startswith(BASE)}
        self.hinge=self.joints['LidJoint'];self.hinge_drive=UsdPhysics.DriveAPI(self.hinge,'angular')
        UsdPhysics.RevoluteJoint(self.hinge).GetLowerLimitAttr().Set(-95.)
        # Engineering press-fit force, estimated within the F2 10--13 N ejection
        # range in Thermo Fisher's 10 mL tip technical note (Figure 2B):
        # https://documents.thermofisher.com/TFS-Assets/LPD/Technical-Notes/finntip-10ml-performance-technote.pdf
        original=UsdPhysics.Joint(self.joints['TipAttachment'])
        self.fit=self._press_fit(str(original.GetPath()),str(original.GetBody1Rel().GetTargets()[0]),
                                 original.GetLocalPos0Attr().Get(),original.GetLocalRot0Attr().Get(),
                                 original.GetLocalPos1Attr().Get(),original.GetLocalRot1Attr().Get())
        self._fit_nozzle_to_tip(a)
        # The two small passive sliders form a floating articulation, so their
        # axes remain exact even under finger contact with the much heavier arm.
        # The axial press-fit remains a maximal-coordinate joint.
        body=self.stage.GetPrimAtPath(self.tool+'/Body')
        filtered=UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel()
        for component in ('Plunger','Ejector'):
            filtered.AddTarget(self.tool+'/'+component)
        UsdPhysics.ArticulationRootAPI.Apply(body)
        mechanism=PhysxSchema.PhysxArticulationAPI.Apply(body)
        mechanism.CreateEnabledSelfCollisionsAttr(True);mechanism.CreateSleepThresholdAttr(0.)
        mechanism.CreateSolverPositionIterationCountAttr(64);mechanism.CreateSolverVelocityIterationCountAttr(16)
        self.fit.CreateExcludeFromArticulationAttr(True)
        self._match_rotor_slots(a)
        self._clear_holder_slot(a)
        self._merge_handle_collision(a)
        self._merge_plunger_button(a)
        self._add_contact_lip(a)

    def _match_rotor_slots(self,a):
        # This task fixes the rotor index during the declared sedimentation model.
        # Its kinematic triangle colliders can therefore match the visible hollow
        # sleeves exactly, including their cone and bottom support.
        for number in range(1,13):
            path=BASE+'Centrifuge/Rotor/Slot'+str(number).zfill(2)
            root=self.stage.GetPrimAtPath(path)
            material=None
            for prim in Usd.PrimRange(root):
                if prim.GetName().startswith('Wall') or prim.GetName()=='TipStop':
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        material=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')[0]
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Mesh) or not any(v in str(prim.GetPath()) for v in ('Sleeve','OrangeAdapter')):continue
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
                shape=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                shape.CreateContactOffsetAttr(.0001);shape.CreateRestOffsetAttr(0.)
                if material:UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')

    def _clear_holder_slot(self,a):
        # The source's 36 mm lower slot cannot pass the measured 37.2 mm red ring.
        # Widen the used slot to 44 mm; visible surface and static collider are one mesh.
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(BASE+'PipettorSet/Stand/SM_FStandLowerBar')):
            if not prim.IsA(UsdGeom.Mesh):continue
            mark=prim.GetAttribute('task:clearSlotWidthM')
            if mark and mark.HasAuthoredValueOpinion():continue
            mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            pose=a.world(str(prim.GetPath()));cloud=points@pose[:3,:3].T+pose[:3,3]
            center=a.world(self.tool)[0,3]
            selected=(np.abs(cloud[:,0]-center)<.019)&(cloud[:,1]<a.world(BASE+'PipettorSet')[1,3]+.018)
            cloud[selected,0]=center+(cloud[selected,0]-center)*(.022/.018)
            inverse=np.linalg.inv(pose);points=cloud@inverse[:3,:3].T+inverse[:3,3]
            mesh.GetPointsAttr().Set([Gf.Vec3f(*v) for v in points])
            mesh.GetExtentAttr().Set([Gf.Vec3f(*points.min(0)),Gf.Vec3f(*points.max(0))])
            normals=np.asarray(mesh.GetNormalsAttr().Get(),dtype=float)
            if normals.ndim==2:
                vertices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
                chosen=selected[vertices] if len(normals)==len(vertices) else selected
                if len(chosen)==len(normals):
                    world=normals@np.linalg.inv(pose[:3,:3]);world[chosen,0]*=.018/.022
                    normals=world@pose[:3,:3];normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
                    mesh.GetNormalsAttr().Set([Gf.Vec3f(*v) for v in normals])
            prim.CreateAttribute('task:clearSlotWidthM',Sdf.ValueTypeNames.Float).Set(.044)

    def _merge_handle_collision(self,a):
        # The solid lower handle is convex. One hull avoids overlapping contacts
        # at the boundaries of the asset's 192 shell wedges; preserve its contour.
        body=self.tool+'/Body';parts=[];points=[]
        inverse=np.linalg.inv(a.world(body))
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(body+'/Collisions')):
            if not prim.IsA(UsdGeom.Mesh) or not prim.GetName().startswith('SM_Handle_'):continue
            mesh=UsdGeom.Mesh(prim);cloud=np.asarray(mesh.GetPointsAttr().Get())
            if cloud.ndim!=2:continue
            pose=inverse@a.world(str(prim.GetPath()))
            points.extend(cloud@pose[:3,:3].T+pose[:3,3]);parts.append(prim)
        if not parts:return
        from scipy.spatial import ConvexHull
        points=np.unique(np.round(np.asarray(points),9),axis=0);hull=ConvexHull(points)
        mesh=UsdGeom.Mesh.Define(self.stage,body+'/Collisions/HandleHull')
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points]);mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
        mesh.CreateFaceVertexIndicesAttr(hull.simplices.reshape(-1).tolist());mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        shape=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim());shape.CreateContactOffsetAttr(.00002);shape.CreateRestOffsetAttr(0.)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        material=UsdShade.MaterialBindingAPI(parts[0]).ComputeBoundMaterial('physics')[0]
        if material:UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
        for prim in parts:UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    def _fit_nozzle_to_tip(self,a):
        # Match the existing engineering tip's 17.6 mm neck bore. Its actual
        # conical seating contact must occur within the 1 mm mounting window.
        body=self.stage.GetPrimAtPath(self.tool+'/Body')
        marker=body.GetAttribute('task:nozzleFitRadiusM')
        if marker and marker.HasAuthoredValueOpinion():return
        zs=np.array([.138,.156,.173]);old_r=np.array([.0068,.0078,.009])
        new_r=np.array([.0083,.00902,.009])
        inverse=np.linalg.inv(a.world(self.tool))
        for prim in Usd.PrimRange(body):
            if not prim.IsA(UsdGeom.Mesh) or 'SM_Nozzle' not in str(prim.GetPath()):continue
            mesh=UsdGeom.Mesh(prim);pose=inverse@a.world(str(prim.GetPath()))
            points=np.asarray(mesh.GetPointsAttr().Get(),float)
            cloud=points@pose[:3,:3].T+pose[:3,3];r=np.linalg.norm(cloud[:,:2],axis=1);outer=r>.004
            radius=np.interp(cloud[outer,2],zs,new_r)
            cloud[outer,:2]*=(radius/r[outer])[:,None]
            local=np.linalg.inv(pose);points=cloud@local[:3,:3].T+local[:3,3]
            mesh.GetPointsAttr().Set([Gf.Vec3f(*v) for v in points])
            mesh.GetExtentAttr().Set([Gf.Vec3f(*points.min(0)),Gf.Vec3f(*points.max(0))])
            normals=np.asarray(mesh.GetNormalsAttr().Get(),float)
            indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),int)
            if normals.ndim==2 and len(normals) in (len(points),len(indices)):
                ids=np.arange(len(points)) if len(normals)==len(points) else indices
                world=normals@np.linalg.inv(pose[:3,:3]);world/=np.linalg.norm(world,axis=1)[:,None];mask=outer[ids]&(np.abs(world[:,2])<.5)
                v=cloud[ids[mask]];slope=np.where(v[:,2]<.156,.04,(.009-.00902)/.017)
                world[mask]=np.column_stack((v[:,:2]/np.linalg.norm(v[:,:2],axis=1)[:,None],-slope))
                normals=world@pose[:3,:3];normals/=np.linalg.norm(normals,axis=1)[:,None]
                mesh.GetNormalsAttr().Set([Gf.Vec3f(*v) for v in normals])
        # Add the changed polymer shell's mass, COM and inertia to the body.
        z=np.linspace(zs[0],zs[-1],1025);dz=np.diff(z);mid=(z[:-1]+z[1:])/2
        before=np.interp(mid,zs,old_r);after=np.interp(mid,zs,new_r);rho=1200.
        dm=rho*np.pi*(after**2-before**2)*dz;added=dm.sum();center=(dm*mid).sum()/added
        polar=(rho*np.pi*(after**4-before**4)*dz/2).sum()
        added_I=np.diag([polar/2+(dm*(mid-center)**2).sum()]*2+[polar])
        mass=UsdPhysics.MassAPI(body);old_mass=float(mass.GetMassAttr().Get())
        pose=inverse@a.world(str(body.GetPath()));rotation=pose[:3,:3]
        com=rotation@np.asarray(mass.GetCenterOfMassAttr().Get())+pose[:3,3]
        q=mass.GetPrincipalAxesAttr().Get();axes=R.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
        inertia=rotation@axes@np.diag(mass.GetDiagonalInertiaAttr().Get())@axes.T@rotation.T
        total=old_mass+added;added_com=np.array([0.,0.,center]);new_com=(old_mass*com+added*added_com)/total
        def shift(m,d):return m*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
        inertia+=shift(old_mass,com-new_com)+added_I+shift(added,added_com-new_com)
        inertia=rotation.T@inertia@rotation;moments,axes=np.linalg.eigh(inertia)
        if np.linalg.det(axes)<0:axes[:,0]*=-1
        q=R.from_matrix(axes).as_quat()
        mass.CreateMassAttr(total);mass.CreateCenterOfMassAttr(Gf.Vec3f(*(rotation.T@(new_com-pose[:3,3]))))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments));mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
        body.CreateAttribute('task:nozzleFitRadiusM',Sdf.ValueTypeNames.Float).Set(.00878)

    def _merge_plunger_button(self,a):
        # The official F2 photograph shows a closed thumb pad. The source had a
        # 0.7 mm center bore and overlapping 0.5 mm cap hulls. Close the visible
        # bore and use one conservative convex button hull with the same top face.
        from scipy.spatial import ConvexHull
        path=self.tool+'/Plunger';inverse=np.linalg.inv(a.world(path));points=[];parts=[]
        for prim in Usd.PrimRange(a.stage.GetPrimAtPath(path+'/Collisions')):
            if not prim.IsA(UsdGeom.Mesh) or not prim.GetName().startswith(('SM_PlungerButton_','SM_PlungerButtonTop_')):continue
            pose=inverse@a.world(str(prim.GetPath()));v=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            points.extend(v@pose[:3,:3].T+pose[:3,3]);parts.append(prim)
        if not parts:raise RuntimeError('Missing native plunger-button geometry')
        points=np.unique(np.round(points,9),axis=0);hull=ConvexHull(points)
        mesh=UsdGeom.Mesh.Define(a.stage,path+'/Collisions/SM_PlungerButtonHull')
        mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points]);mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
        mesh.CreateFaceVertexIndicesAttr(hull.simplices.reshape(-1).tolist());mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        shape=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim());shape.CreateContactOffsetAttr(.00002);shape.CreateRestOffsetAttr(0.)
        material=UsdShade.MaterialBindingAPI(parts[0]).ComputeBoundMaterial('physics')[0]
        if material:UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
        for prim in parts:UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        cap=UsdGeom.Cylinder.Define(a.stage,path+'/ButtonCenter');cap.CreateRadiusAttr(.0007);cap.CreateHeightAttr(.0005);cap.CreateAxisAttr('Z')
        center=(inverse@a.world(self.tool)@np.array([0.,0.,.34225,1.]))[:3]
        UsdGeom.XformCommonAPI(cap).SetTranslate(Gf.Vec3d(*center))
        for prim in Usd.PrimRange(a.stage.GetPrimAtPath(path)):
            if prim.IsA(UsdGeom.Mesh) and 'SM_PlungerButtonTop' in prim.GetName() and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible':
                material=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                if material:UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(material);break

    def _add_contact_lip(self,a):
        # The supplied sleeve has radial clearance around the tip and cannot eject it.
        # Add its missing inward-facing contact lip, visible and collidable in this task layer.
        ejector=a.tool+'/Ejector'
        tool_to_ejector=np.linalg.inv(a.world(ejector))@a.world(a.tool)
        material=None
        for part in Usd.PrimRange(a.stage.GetPrimAtPath(ejector)):
            if part.IsA(UsdGeom.Mesh):
                material=UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()[0]
                if material:break
        for i in range(24):
            angles=np.array([i,i+1])*2*np.pi/24
            points=np.array([[r*np.cos(t),r*np.sin(t),z] for z in (.1505,.152) for r in (.0089,.00975) for t in angles])
            points=points@tool_to_ejector[:3,:3].T+tool_to_ejector[:3,3]
            mesh=UsdGeom.Mesh.Define(a.stage,ejector+'/ContactLip/Segment'+str(i))
            mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points])
            mesh.CreateFaceVertexCountsAttr([4]*6)
            mesh.CreateFaceVertexIndicesAttr([0,1,3,2,4,6,7,5,0,4,5,1,2,3,7,6,0,2,6,4,1,5,7,3])
            mesh.CreateSubdivisionSchemeAttr('none')
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            shape=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim());shape.CreateContactOffsetAttr(.00002);shape.CreateRestOffsetAttr(0.)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
            if material:UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    async def initialize(self):
        from isaacsim.core.api import World
        from isaacsim.core.simulation_manager import SimulationManager as SM
        from isaacsim.core.experimental.prims import RigidPrim
        World.clear_instance()
        self.simulation=World(physics_dt=self.dt,rendering_dt=1/self.a.fps,stage_units_in_meters=1.,physics_prim_path='/World/PhysicsScene')
        await self.simulation.initialize_simulation_context_async()
        SM.enable_fabric(False);await self.simulation.reset_async();omni.timeline.get_timeline_interface().pause()
        native_dt=float(SM.get_physics_dt())
        if abs(native_dt-self.dt)>1e-10 or abs(1/(self.a.fps*self.dt)-round(1/(self.a.fps*self.dt)))>1e-8:
            raise RuntimeError('Native physics timestep does not match the control clock')

        self.system=robot.create_view(self.a.meta['robot'])
        self.target=robot.home_targets(self.a.meta['robot']);self.previous_target=self.target.copy()
        self.system.set_dof_positions(self.target)  # Initial reset only.
        self.system.set_dof_position_targets(self.target)
        self.body_paths=[str(p.GetPath()) for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()]
        self.body_view=RigidPrim(self.body_paths)
        self.views={path:RigidPrim(path) for path in self.body_paths if path.startswith(BASE)}
        self.a.material.views=self.views
        self.subscription=self.sim.subscribe_contact_report_events(self._contact)
        for _ in range(round(1/self.dt)):
            robot.gravity_compensate(self.system,self.a.meta['robot']);SM.step()
        if self.fitted_tip is None:raise RuntimeError('Prepared tip press-fit broke during initialization')
        self.snapshot()
        expected=self.world(self.tool)@self.fitted_relative
        if np.linalg.norm(self.world(self.tip)[:3,3]-expected[:3,3])>.0002:
            raise RuntimeError('Prepared press-fit did not remain seated during settling')
        self.ready=True
        self.a.tool_home=self.world(self.tool).copy()
        self.a.material.apply(self.a.process,native=True)
        self.contacts.clear();self.unintended_contacts.clear();self.unexpected_lid_contacts.clear()
        self.time=0.;self.a.process.time_s=0.;self.physics_time_origin=SM.get_simulation_time()
        self.max_joint_speed=0.;self.max_joint_acceleration=0.;self.previous_velocity=np.zeros(18)
        self.arm_indices=sum((m['arm'] for m in self.a.meta['robot']['indices'].values()),[])
        self.last_plunger=self.travel(self.tool+'/Plunger')
        self.button_down={};self.balance_tare_g=0.;self.balance_tared=False;self.scale_force_g=0.;self.last_balance_display=None
        self.run_until=None;self.tip_origin=None;self.tip_source_round=None;self.pump_peak=0.;self.pump_phase='idle';self.pump_last=0.
        self.transfer_packet=None;self.actual_transfers=[];self.rock_extremes=[];self.last_rock=0
        self.aspiration_sequence=0;self.rock_axis=None
        self.process_events=[];self.new_tip_count=1
        self.used_tips=set();self.ejection_start={};self.ejection_rest_since={};self.ejection_poses={};self.tip_points={};self.scale_samples=[];self.scale_history=[];self.weighings=[]
        self.last_lid_angle=self.angle();self.lid_closed_state=abs(self.last_lid_angle)<1.;self.mix_pellet=self.a.process.tubes['tube_1'].contents.pellet_g
        self.last_display=None;self.pump_phase='idle';self.pump_peak=0.;self.pump_accounted=0.;self.pump_source=None
        self.tip_outlet_local=self._outlet_local(self.tip)
        return self

    def snapshot(self):
        positions,quaternions=self.body_view.get_world_poses()
        positions=positions.numpy();rotations=R.from_quat(np.roll(quaternions.numpy(),-1,axis=1)).as_matrix()
        self.transforms={path:transform(p,r) for path,p,r in zip(self.body_paths,positions,rotations)}
        self.actual_q_all=self.system.get_dof_positions().numpy()[0].astype(float)
        self.actual_velocity_all=self.system.get_dof_velocities().numpy()[0].astype(float)
        self.actual_q={side:self.actual_q_all[self.a.meta['robot']['indices'][side]['arm']].copy() for side in ('left','right')}
        self.actual_opening={side:float(self.actual_q_all[self.a.meta['robot']['indices'][side]['fingers']].mean()) for side in ('left','right')}

    def world(self,path):
        if path in self.transforms:return self.transforms[path].copy()
        if path in self.aliases:
            body,relative=self.aliases[path];return self.transforms[body]@relative
        prim=self.stage.GetPrimAtPath(path)
        if not prim:raise ValueError('Missing physical frame '+path)
        parent=prim
        while parent and str(parent.GetPath()) not in self.transforms:parent=parent.GetParent()
        if parent:
            root=str(parent.GetPath())
            if path not in self.local_cache:
                cache=UsdGeom.XformCache();self.local_cache[path]=(root,np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(parent)).T)@np.asarray(cache.GetLocalToWorldTransform(prim)).T)
            root,relative=self.local_cache[path];return self.transforms[root]@relative
        return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T

    def _contact(self,headers,data):
        sleeve_impulse=np.zeros(3)
        sleeve_pair=tuple(sorted((self.fitted_tip,self.tool+'/Ejector'))) if self.fitted_tip else None
        for h in headers:
            if not h.num_contact_data:continue
            ix=iy=iz=0.
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                value=data[i].impulse;ix+=value[0];iy+=value[1];iz+=value[2]
            squared=ix*ix+iy*iy+iz*iz
            if squared<=(1e-5*self.dt)**2:continue
            impulse=np.array([ix,iy,iz]);force=math.sqrt(squared)/self.dt
            pair=tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.actor0,h.actor1)))
            finger=next((v for v in pair if v.startswith('/World/DualArm/') and 'finger' in v),None)
            if finger and any(v in pair for v in (self.tool+'/Ejector',self.tool+'/Plunger')):
                shapes=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)]
                for component in ('Ejector','Plunger'):
                    if any('SM_'+component+'Button' in v for v in shapes):
                        entry=self.button_contacts.setdefault((component,finger),dict(samples=0,maximum_force_n=0.,last_time_s=0.))
                        entry['samples']+=1;entry['maximum_force_n']=max(entry['maximum_force_n'],force);entry['last_time_s']=self.time
            if pair==sleeve_pair:sleeve_impulse+=impulse
            self.frame_contacts[pair]=self.frame_contacts.get(pair,np.zeros(3))+impulse
            values=self.contacts.setdefault(pair,{'samples':0,'maximum_force_n':0.,'last_time_s':0.,'last_impulse_Ns':[0.,0.,0.]})
            values['samples']+=1
            if force>values['maximum_force_n']:
                values['maximum_force_n']=force;values['maximum_force_time_s']=self.time
                values['maximum_force_colliders']=[str(PhysicsSchemaTools.intToSdfPath(v)) for v in (h.collider0,h.collider1)]
                values['maximum_force_vector_n']=(impulse/self.dt).tolist()
            values['last_time_s']=self.time;values['last_impulse_Ns']=impulse.tolist()
            arm=next((p for p in pair if p.startswith('/World/DualArm/')),None)
            other=next((p for p in pair if not p.startswith('/World/DualArm/')),None)
            if arm and other and force>1.:
                finger='finger' in arm
                permitted=other in {BASE+'Tube1/Body',BASE+'Tube1/Cap',BASE+'Tube2/Body',BASE+'Tube2/Cap',self.tool+'/Body',self.tool+'/Plunger',self.tool+'/Ejector',BASE+'Centrifuge/Lid',BASE+'Centrifuge/StartStopButton',BASE+'Centrifuge/OpenButton',BASE+'Balance/TareButton'}
                unwanted=(not finger and not arm.endswith('panda_link0')) or (finger and not permitted)
                if unwanted and len(self.unintended_contacts)<30:self.unintended_contacts.append(dict(seconds=self.time,actors=pair,force_n=force))
            if all(p.startswith('/World/DualArm/') for p in pair) and '/LeftArm/' in pair[0] and '/RightArm/' in pair[1] and force>1.:
                if len(self.unintended_contacts)<30:self.unintended_contacts.append(dict(seconds=self.time,actors=pair,force_n=force))
            if arm and BASE+'Centrifuge/Lid' in pair and 'finger' not in arm and force>1.:
                if len(self.unexpected_lid_contacts)<30:self.unexpected_lid_contacts.append(dict(seconds=self.time,actors=pair,force_n=force,phase=self.a.title))

        if sleeve_pair is not None and self.ready:
            force=abs(float(sleeve_impulse@self.world(self.tool)[:3,2]))/self.dt
            self.tip_sleeve_axial_peak[self.fitted_tip]=max(self.tip_sleeve_axial_peak.get(self.fitted_tip,0.),force)

    def contact(self,path,other=None,*,recent=False):
        rows=[v for pair,v in self.contacts.items() if path in pair and (other is None or other in pair) and (not recent or self.time-v['last_time_s']<.10)]
        return {'samples':sum(v['samples'] for v in rows),'maximum_force_n':max([v['maximum_force_n'] for v in rows],default=0.)}

    def button_contact(self,name,recent=False):
        rows=[v for (component,finger),v in self.button_contacts.items() if component==name and (not recent or self.time-v['last_time_s']<.10)]
        return dict(samples=sum(v['samples'] for v in rows),maximum_force_n=max([v['maximum_force_n'] for v in rows],default=0.))

    def travel(self,path,normal=None):
        if normal is None:
            anchor=self.world(self.tool+'/Body')@np.linalg.inv(self.relative[self.tool+'/Body'])
            rest=anchor@self.relative[path];normal=anchor[:3,2]
        else:rest=self.rest[path]
        return float((rest[:3,3]-self.world(path)[:3,3])@normal)

    def angle(self):
        return float(R.from_matrix(self.a.world(BASE+'Centrifuge')[:3,:3].T@self.world(BASE+'Centrifuge/Lid')[:3,:3]).as_euler('xyz',degrees=True)[0])

    def hold_lid_open(self):
        self.hinge_drive.GetStiffnessAttr().Set(math.radians(.25))
        self.hinge_drive.GetDampingAttr().Set(math.radians(1.))
        self.hinge_drive.GetTargetPositionAttr().Set(-95.)
        self.pending_drive={'joint':str(self.hinge.GetPath()),'event':'lid_hold_open',
            'stiffness':self.hinge_drive.GetStiffnessAttr().Get(),
            'damping':self.hinge_drive.GetDampingAttr().Get(),
            'target_degrees':self.hinge_drive.GetTargetPositionAttr().Get()}

    def _step_physics(self):
        from isaacsim.core.simulation_manager import SimulationManager as SM
        tick=time.monotonic();SM.step();self.time+=self.dt;self.performance['physics_s']+=time.monotonic()-tick
        actual=self.system.get_dof_velocities().numpy()[0]
        self.max_joint_speed=max(self.max_joint_speed,float(np.abs(actual[self.arm_indices]).max()))
        self.max_joint_acceleration=max(self.max_joint_acceleration,float(np.abs(actual[self.arm_indices]-self.previous_velocity[self.arm_indices]).max())/self.dt)
        self.previous_velocity=actual.copy()

    def _commit_frame(self,began):
        from isaacsim.core.simulation_manager import SimulationManager as SM
        native_elapsed=SM.get_simulation_time()-self.physics_time_origin
        if abs(native_elapsed-self.time)>1e-7:
            raise RuntimeError('Native physics time diverged from episode time: '+repr((native_elapsed,self.time)))
        # Native output writeback also keeps runtime joint authoring in the
        # current physical frames during no-render execution.
        self.px.update_transformations(False,True,False,False)
        self.previous_target=self.target.copy()
        tick=time.monotonic();self.snapshot();self.performance['readback_s']+=time.monotonic()-tick
        for closure in self.closures.values():closure.observe(self)
        self.observe_devices()
        self.a.process.time_s=self.time;self.a.material.apply(self.a.process,native=True)
        if getattr(self,'validator',None):self.validator.observe(self.a)
        self.performance['frames']+=1;self.performance['target_s']+=time.monotonic()-began

    def _outlet_local(self,path):
        root=np.linalg.inv(self.world(path));cloud=[]
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path)):
            if not prim.IsA(UsdGeom.Mesh) or prim.GetName().startswith('Material'):continue
            if UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
            pose=root@self.world(str(prim.GetPath()))
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            cloud.append(points@pose[:3,:3].T+pose[:3,3])
        points=np.concatenate(cloud);self.tip_points[path]=points
        return points[points[:,2]<points[:,2].min()+1e-5].mean(axis=0)

    def _vessel_at(self,outlet,*,aspirating=False):
        candidates = []
        for name in ('tube_1', 'waste'):
            path = self.a.material.targets[name][0]
            m = self.world(path)
            local = (np.linalg.inv(m) @ np.r_[outlet, 1.])[:3]
            table = self.a.material.profiles[name]
            top = float(table[-1, 0])
            if not table[0, 0] < local[2] < top + .02:
                continue
            if name in self.a.process.tubes and self.closures['Tube1'].state != 'free':
                continue
            fall = 0.
            if not aspirating and local[2] > top:
                # A falling stream meets the tilted mouth at the projected
                # crossing, not at the nozzle's local horizontal coordinate.
                down = -m[2, :3]
                if down[2] >= -1e-9:
                    continue
                fall = (top - local[2]) / down[2]
                if fall >= .02:
                    continue
                local += fall * down
            radius = float(np.interp(local[2], table[:, 0], table[:, 2]))
            if np.linalg.norm(local[:2]) > max(.001, radius - .0005):
                continue
            if not aspirating:
                candidates.append((fall, name))
                continue
            contents = self.a.process.contents(name)
            cavity = self.a.material.visuals.cavities[name]
            up = m[2, :3]
            normal, level = cavity.plane(contents.carrier_ml, up)
            if level - float(local @ normal) < .0005:
                continue
            if name in self.a.process.tubes:
                _, pellet = cavity.plane(contents.pellet_g / .65, up)
                clearance = float(local @ normal) - pellet
                if clearance < self.a.process.p['separation_model']['safe_tip_clearance_above_pellet_m']:
                    continue
            return name
        return min(candidates)[1] if candidates else None

    def _move_liquid(self,source,destination,amount):
        process=self.a.process
        src=process.tip if source=='tip' else process.contents(source)
        dst=process.tip if destination=='tip' else process.contents(destination)
        amount=min(float(amount),src.carrier_ml)
        if amount<=1e-9:return 0.
        packet=src.withdraw(amount);dst.add(packet)
        if destination=='tip':
            self.tip_origin=source;self.tip_source_round=len(process.completed_runs)-1
            self.used_tips.add(self.fitted_tip)
        elif source=='tip' and destination in process.tubes:
            tube=process.tubes[destination]
            if self.tip_origin=='wash_bottle':tube.wash_added_ml+=packet.carrier_ml
            process.last_material_change_s[destination]=self.time
        elif source=='tip' and destination=='waste' and self.tip_origin in process.tubes:
            process.tubes[self.tip_origin].removed_ml[self.tip_source_round]+=packet.carrier_ml
        return packet.carrier_ml

    def _observe_pump(self):
        stroke=self.travel(self.tool+'/Plunger');delta=stroke-self.last_plunger
        self.last_plunger=stroke
        if self.fitted_tip is None:return
        tip_pose=self.world(self.fitted_tip)
        outlet=(tip_pose@np.r_[self.tip_outlet_local,1.])[:3]
        selected=float(self.stage.GetPrimAtPath(self.tool).GetAttribute('pipettor:settingMl').Get())
        if self.pump_phase=='idle':
            self.pump_peak=max(self.pump_peak,stroke)
            if self.a.process.tip.carrier_ml>1e-6 and stroke>.00015 and delta>0:
                self.pump_phase='dispense';self.pump_accounted=0.;self.pump_initial=self.a.process.tip.carrier_ml
                self.pump_source=self._vessel_at(outlet)
                self.pump_deliveries = {}
            elif self.pump_peak>.010 and self.pump_peak-stroke>.00025:
                source=self._vessel_at(outlet,aspirating=True)
                if source is not None:
                    self.pump_phase='aspirate';self.pump_accounted=0.;self.pump_source=source;self.aspiration_sequence+=1
                elif stroke<.0002:self.pump_peak=0.
        if self.pump_phase=='aspirate':
            target=selected*float(np.clip((self.pump_peak-stroke)/.012,0,1))
            if target>self.pump_accounted:
                source=self._vessel_at(outlet,aspirating=True)
                if source is not None and source==self.pump_source:
                    self._move_liquid(source,'tip',target-self.pump_accounted)
                self.pump_accounted=target
            if stroke<.0002:
                if self.pump_source and self.a.process.tip.carrier_ml>0:
                    self.process_events.append(dict(component='Aspiration',source=self.pump_source,amount_ml=self.a.process.tip.carrier_ml,tip=self.fitted_tip,seconds=self.time))
                self.pump_phase='idle';self.pump_peak=0.
        elif self.pump_phase=='dispense':
            target=self.pump_initial*float(np.clip(stroke/.012,0,1))
            if target>self.pump_accounted:
                destination=self._vessel_at(outlet) or 'spill'
                delivered=self._move_liquid('tip',destination,target-self.pump_accounted)
                if delivered > 0.:
                    self.pump_deliveries[destination] = self.pump_deliveries.get(destination, 0.) + delivered
                if delivered and destination!='spill':
                    self.a.flow.update(outlet,self.a.material.targets[destination][0],self.a.material.profiles[destination],self.a.process,flow_ml_s=delivered*self.a.fps)
                self.pump_accounted=target
            if self.a.process.tip.carrier_ml<1e-8:
                # The outlet may move between vessels during one stroke.
                # Record what actually arrived at each recipient.
                self.actual_transfers.extend(
                    dict(source=self.tip_origin, destination=recipient, amount_ml=amount,
                         tip=self.fitted_tip, seconds=self.time)
                    for recipient, amount in self.pump_deliveries.items()
                )
                self.pump_phase='spent';self.a.flow.hide()
        elif self.pump_phase=='spent' and stroke<.0002:
            self.pump_phase='idle';self.pump_peak=0.

    def tip_containment(self,tip):
        if tip not in self.tip_points:self._outlet_local(tip)
        pose=np.linalg.inv(self.world(BASE+'TipDisposal/Body'))@self.world(tip)
        points=self.tip_points[tip]@pose[:3,:3].T+pose[:3,3]
        low,high=np.asarray(self.a.meta['tip_disposal']['inner_bounds_local_m'])
        inside=bool(np.all(points>=low-.0002) and np.all(points<=high+.0002))
        return dict(inside=inside,bounds_local_m=[points.min(0).tolist(),points.max(0).tolist()])

    def _observe_tips(self):
        if self.fitted_tip:
            pose=self.world(self.fitted_tip);expected=self.world(self.tool)@self.fitted_relative
            if self.travel(self.tool+'/Ejector')>.001 and self.button_contact('Ejector',recent=True)['samples'] and self.fitted_tip not in self.ejection_start:
                self.ejection_start[self.fitted_tip]=(pose[2,3],False)
            def frame(index):
                q=getattr(self.fit,'GetLocalRot%dAttr'%index)().Get()
                return transform(getattr(self.fit,'GetLocalPos%dAttr'%index)().Get(),R.from_quat([*q.GetImaginary(),q.GetReal()]))
            zero=self.world(self.tool+'/Body')@frame(0);one=pose@frame(1)
            withdrawal=float((zero[:3,3]-one[:3,3])@zero[:3,2])
            if withdrawal>=float(self.tip_parameters['release_travel_m']):
                tip=self.fitted_tip
                button=self.button_contact('Ejector',recent=True);sleeve=self.contact(tip,self.tool+'/Ejector',recent=True)
                self.tip_releases[tip]=dict(seconds=self.time,axial_m=withdrawal,friction_n=float(self.tip_parameters['maximum_resistance_n']),
                    button_contact_samples=button['samples'],sleeve_contact_samples=sleeve['samples'],
                    sleeve_axial_force_n=self.tip_sleeve_axial_peak.get(tip,0.))
                self.fit.GetJointEnabledAttr().Set(False);self.fitted_tip=None
                self.process_events.append(dict(component='TipAxialRelease',tip=tip,**self.tip_releases[tip]))
                if button['samples'] and sleeve['samples']:self.ejection_start.setdefault(tip,(pose[2,3],False))
            elif np.linalg.norm(pose[:3,3]-expected[:3,3])>.003:
                raise RuntimeError('Press-fit pose diverged without axial withdrawal')
        for tip,(z,recorded) in list(self.ejection_start.items()):
            if recorded:continue
            drop=float(z-self.world(tip)[2,3])
            sleeve=self.contact(tip,self.tool+'/Ejector');box=self.contact(tip,BASE+'TipDisposal/Body')
            contained=self.tip_containment(tip)
            pose=np.linalg.inv(self.world(BASE+'TipDisposal/Body'))@self.world(tip)
            previous=self.ejection_poses.get(tip,pose);self.ejection_poses[tip]=pose.copy()
            slow=np.linalg.norm(pose[:3,3]-previous[:3,3])*self.a.fps<.01 and R.from_matrix(previous[:3,:3].T@pose[:3,:3]).magnitude()*self.a.fps<.1
            if contained['inside'] and slow:self.ejection_rest_since.setdefault(tip,self.time)
            else:self.ejection_rest_since.pop(tip,None)
            stable=self.time-self.ejection_rest_since.get(tip,self.time)
            if drop>.04 and sleeve['samples'] and box['samples'] and stable>=.5:
                self.records.append(dict(component='TipEjection',tip=tip,drop_m=drop,button_contact=self.button_contact('Ejector'),sleeve_contact=sleeve,container_contact=box,inside_container=True,stable_s=stable,native_axial_release=tip in self.tip_releases,press_fit_release=self.tip_releases.get(tip),tip_bounds_local_m=contained['bounds_local_m'],seconds=self.time))
                self.ejection_start[tip]=(z,True)
    def _latch(self,closed):
        path=BASE+'Centrifuge/Physics/ContactLatch'
        prim=self.stage.GetPrimAtPath(path)
        if not closed:
            if prim:UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(False)
            return
        base=BASE+'Centrifuge/Base';lid=BASE+'Centrifuge/Lid'
        joint=UsdPhysics.FixedJoint.Define(self.stage,path)
        joint.CreateBody0Rel().SetTargets([base]);joint.CreateBody1Rel().SetTargets([lid])
        relative=np.linalg.inv(self.world(base))@self.world(lid);q=R.from_matrix(relative[:3,:3]).as_quat()
        joint.CreateLocalPos0Attr(Gf.Vec3f(*relative[:3,3]));joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
        joint.CreateCollisionEnabledAttr(False);joint.CreateJointEnabledAttr(True)

    def tube_mass_g(self,name):
        return 1000*sum(float(self.views[path].get_masses().numpy().reshape(-1)[0]) for path in (BASE+name+'/Body',BASE+name+'/Cap',self.closures[name].carrier))

    def _lid_fingers_clear(self, lid):
        if not hasattr(self,'lid_hand_envelope'):
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
            def bounds(path):
                prim = self.stage.GetPrimAtPath(path)
                box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                return np.asarray(box.GetMin()),np.asarray(box.GetMax())

            low,high = bounds(lid)
            fingers = {}
            for arm in self.a.meta['robot']['arms'].values():
                for key in ('left_finger','right_finger'):
                    path = arm[key]
                    finger_low,finger_high = bounds(path)
                    fingers[path] = np.linalg.norm(np.maximum(abs(finger_low),abs(finger_high)))
            self.lid_hand_envelope = (low,high,fingers)

        low,high,fingers = self.lid_hand_envelope
        lid_pose = self.world(lid)
        for path,radius in fingers.items():
            position = self.world(path)[:3,3]
            local = lid_pose[:3,:3].T@(position-lid_pose[:3,3])
            distance = np.linalg.norm(local-np.clip(local,low,high))
            # Clear the lid by one finger radius beyond the rigid finger itself
            # before treating the lid as unattended.
            if distance <= 2*radius:
                return False
        return True

    def _coasting_lid_contact(self, angle, touched, lid):
        gap = abs(angle)
        seat_angle = .15
        seat_dwell_s = .10
        witness = getattr(self,'lid_closing_contact',None)
        if self.lid_closed_state or (touched and gap < seat_angle):
            self.lid_closing_contact = None
            return None
        if witness is not None and gap > witness['minimum_gap_deg'] + seat_angle:
            witness = None
        if touched and gap < abs(self.last_lid_angle) and gap >= seat_angle:
            witness = dict(finger_contact_s=self.time,finger_contact_angle_deg=angle,
                           minimum_gap_deg=gap,first_seated_s=None,
                           contact=self.contact(lid,recent=True))
        if witness is not None:
            witness['minimum_gap_deg'] = min(witness['minimum_gap_deg'],gap)
            if gap >= seat_angle or not self._lid_fingers_clear(lid):
                witness['first_seated_s'] = None
            elif witness['first_seated_s'] is None:
                witness['first_seated_s'] = self.time
            elif self.time-witness['first_seated_s'] >= seat_dwell_s:
                # The latch can seat after the hand releases the same closing
                # swing. Wait for the lid to settle within its closed range.
                self.lid_closing_contact = None
                return dict(finger_contact_s=witness['finger_contact_s'],
                            finger_contact_angle_deg=witness['finger_contact_angle_deg'],
                            **witness['contact'])
        self.lid_closing_contact = witness
        return None

    def _observe_controls(self):
        for name,data in self.a.meta['device_buttons'].items():
            path=BASE+data['device']+'/'+data['body'];normal=self.world(BASE+data['device'])[:3,:3]@np.asarray(data['normal'])
            joint_name={'TareButton':'TareJoint','StartButton':'StartStopButtonJoint','OpenButton':'OpenButtonJoint'}[name]
            maximum=-float(UsdPhysics.PrismaticJoint(self.joints[joint_name]).GetLowerLimitAttr().Get())
            travel=self.travel(path,normal)
            touched=any(self.contact(path,arm[k],recent=True)['samples'] for arm in self.a.meta['robot']['arms'].values() for k in ('left_finger','right_finger'))
            down=travel>=.95*maximum
            if down and touched and not self.button_down.get(name,False):
                self.records.append(dict(component=name,travel_m=travel,stroke_m=maximum,seconds=self.time,**self.contact(path,recent=True)))
                if name=='TareButton' and self.scale_samples:
                    self.balance_tare_g=float(np.mean(self.scale_samples[-min(len(self.scale_samples),24):]));self.balance_tared=True
                elif name=='OpenButton' and not self.a.process.running and self.lid_closed_state:
                    self._latch(False);self.hinge_drive.GetStiffnessAttr().Set(math.radians(2.));self.hinge_drive.GetDampingAttr().Set(math.radians(.35));self.hinge_drive.GetTargetPositionAttr().Set(-35.)
                    instruments.set_feedback(self.stage,BASE+'Centrifuge',done=True)
                elif name=='StartButton' and self.a.process.running:
                    self.a.process.running=False;self.a.process.last_rpm=0.;self.run_until=None
                    instruments.set_feedback(self.stage,BASE+'Centrifuge',locked=True)
                elif name=='StartButton' and not self.a.process.running:
                    seated=[]
                    for tube,index in (('Tube1',1),('Tube2',7)):
                        actual=self.world(BASE+tube);slot=self.a.rotor_seat(index)
                        seated.append(np.linalg.norm(actual[:3,3]-slot[:3,3])<.002 and np.arccos(np.clip((slot[:3,:3].T@actual[:3,:3])[2,2],-1,1))<np.deg2rad(2) and self.closures[tube].sealed)
                    masses=[self.tube_mass_g(n) for n in ('Tube1','Tube2')]
                    balanced=abs(masses[0]-masses[1])<=self.a.process.p['balance_tolerance_g']
                    valid=abs(self.angle())<1. and all(seated) and balanced
                    if valid:
                        self.a.process.running=True;self.a.process.hold_s=0.;self.run_until=self.time+self.a.process.p['centrifuge_program']['hold_s']
                        self.a.process.last_rpm=self.a.process.p['centrifuge_program']['speed_rpm'];self._latch(True)
                        instruments.set_feedback(self.stage,BASE+'Centrifuge',locked=True,running=True)
                    else:instruments.set_feedback(self.stage,BASE+'Centrifuge',imbalance=not balanced)
            if down and touched:self.button_down[name]=True
            elif travel<.5*maximum:self.button_down[name]=False
        angle=self.angle();lid=BASE+'Centrifuge/Lid'
        touched=any(self.contact(lid,arm[k],recent=True)['samples'] for arm in self.a.meta['robot']['arms'].values() for k in ('left_finger','right_finger'))
        coasting_contact = self._coasting_lid_contact(angle,touched,lid)
        if touched and abs(angle)<.15 and not self.lid_closed_state:
            self.lid_closed_state=True
            self._latch(True);self.records.append(dict(component='LidClose',angle_deg=angle,seconds=self.time,**self.contact(lid,recent=True)))
            instruments.set_feedback(self.stage,BASE+'Centrifuge',locked=True)
        elif coasting_contact is not None:
            self._latch(True)
            self.lid_closed_state = True
            self.records.append(dict(component='LidClose',angle_deg=angle,seconds=self.time,
                                     **coasting_contact))
            instruments.set_feedback(self.stage,BASE+'Centrifuge',locked=True)
        if touched and angle< -94. and self.lid_closed_state:
            self.lid_closed_state=False
            self.hinge_drive.GetTargetPositionAttr().Set(-95.);self.hinge_drive.GetStiffnessAttr().Set(math.radians(.25));self.hinge_drive.GetDampingAttr().Set(math.radians(1.))
            self.records.append(dict(component='LidOpen',angle_deg=angle,seconds=self.time,**self.contact(lid,recent=True)))
        self.last_lid_angle=angle

    def _observe_balance(self):
        pair=tuple(sorted((BASE+'Balance/Base',BASE+'WeighingSupport')))
        impulse=self.frame_contacts.get(pair,np.zeros(3))
        measured=abs(float(impulse[2]))*self.a.fps/9.81*1000
        self.scale_samples.append(measured);self.scale_samples=self.scale_samples[-round(4*self.a.fps):]
        self.scale_force_g=float(np.mean(self.scale_samples[-min(24,len(self.scale_samples)):]))
        reading=self.scale_force_g-self.balance_tare_g
        displayed=round(float(np.clip(reading,-500,500)),2)
        if displayed==0.:displayed=0.
        if displayed!=getattr(self,'last_balance_display',None):
            instruments.set_display_mass(self.stage,BASE+'Balance',displayed)
            self.last_balance_display=displayed
        tube=self.world(BASE+'Tube1');cup=self.world(BASE+'WeighingSupport')
        floor=float(self.stage.GetPrimAtPath(BASE+'WeighingSupport').GetAttribute('beaker:innerFloorZ').Get())
        target=(cup@np.r_[0,0,floor,1.])[:3]
        fingers=[arm[k] for arm in self.a.meta['robot']['arms'].values() for k in ('left_finger','right_finger')]
        released=not any(self.contact(BASE+'Tube1/'+part,p,recent=True)['samples'] for p in fingers for part in ('Body','Cap'))
        local=np.linalg.inv(cup)@tube
        radius=float(self.stage.GetPrimAtPath(BASE+'WeighingSupport').GetAttribute('beaker:openingClearRadius').Get())
        supported=self.contact(BASE+'Tube1/Body',BASE+'WeighingSupport',recent=True)['samples']>0
        contained=np.linalg.norm(local[:2,3])<radius-.0014 and abs(local[2,3]-floor)<.002
        previous=getattr(self,'scale_tube_previous',None);self.scale_tube_previous=tube.copy()
        motionless=previous is not None and np.linalg.norm(tube[:3,3]-previous[:3,3])*self.a.fps<.005 and R.from_matrix(previous[:3,:3].T@tube[:3,:3]).magnitude()*self.a.fps<.1
        stable=self.balance_tared and released and supported and contained and motionless and self.closures['Tube1'].sealed
        self.scale_history.append((self.time,reading,stable));self.scale_history=[r for r in self.scale_history if self.time-r[0]<=self.a.process.p['balance_stable_s']]
        if stable and self.scale_history and self.time-self.scale_history[0][0]>=self.a.process.p['balance_stable_s']-1/self.a.fps and all(r[2] for r in self.scale_history):
            values=np.array([r[1] for r in self.scale_history])
            if values.max()-values.min()<.05:
                record=dict(tube='tube_1',mass_g=float(values.mean()),stable_s=self.time-self.scale_history[0][0],seconds=self.time)
                if not self.weighings:self.weighings.append(record)
                self.a.process.balance_readings['tube_1']=record

    def _observe_resuspension(self):
        process = self.a.process
        tube = process.tubes['tube_1']
        if (not self.closures['Tube1'].sealed
                or tube.wash_added_ml <= process.p['wash_volume_ml'] - .05
                or len(process.completed_runs) != 1):
            return

        axis = self.world(BASE+'Tube1')[:3, 2]
        angle = math.degrees(math.acos(float(np.clip(axis[2], -1, 1))))
        if angle <= 34:
            return
        # A dropped tube can alternate rapidly while tumbling. Count an
        # extreme only while both fingers of one hand hold the tube body.
        if not any(
            all(self.contact(BASE+'Tube1/Body', arm[finger], recent=True)['samples']
                for finger in ('left_finger', 'right_finger'))
            for arm in self.a.meta['robot']['arms'].values()
        ):
            return

        if self.rock_axis is None:
            self.rock_axis = axis[:2] / np.linalg.norm(axis[:2])
        sign = 1 if axis[:2] @ self.rock_axis >= 0 else -1
        if sign != self.last_rock:
            self.last_rock = sign
            self.rock_extremes.append(dict(sign=sign, seconds=self.time))
            tube.rock_half_cycles += 1
            moved = min(tube.contents.pellet_g, self.mix_pellet / 8)
            tube.contents.pellet_g -= moved
            tube.contents.suspended_g += moved

    def observe_devices(self):
        """State changes depend on physical sensors, for expert and agent alike."""
        self._observe_tips();self._observe_pump();self._observe_balance();self._observe_controls()
        self._observe_resuspension()
        process = self.a.process
        if process.running:
            if abs(self.angle())>1.:raise RuntimeError('Centrifuge opened during physical timed operation')
            dt=1/self.a.fps;process.hold_s+=dt
            for tube in process.tubes.values():tube.centrifuge_exposure_s[1]+=dt
            if self.time>=self.run_until:
                # Declared hidden-process approximation, gated by the complete
                # physically timed, closed-lid cycle. Preserve all material.
                for tube in process.tubes.values():
                    tube.contents.pellet_g+=tube.contents.suspended_g
                    tube.contents.suspended_g=0.
                process.running=False;process.last_rpm=0.;process.round_index=2
                process.completed_runs.append(dict(round=2,hold_s=process.hold_s,executed_in_episode=True))
                instruments.set_feedback(self.stage,BASE+'Centrifuge',locked=True,done=True)
        program=process.p['centrifuge_program']
        display=((program['speed_rpm'],int(program['hold_s'])) if not process.running and process.round_index<2
                 else (process.last_rpm,int(max(0.,(self.run_until or 0)-self.time))))
        if display!=self.last_display:instruments.set_display(self.stage,BASE+'Centrifuge',*display);self.last_display=display

    def close(self):
        self.subscription=None;self.joint_subscription=None;self.ready=False
        omni.timeline.get_timeline_interface().stop()
