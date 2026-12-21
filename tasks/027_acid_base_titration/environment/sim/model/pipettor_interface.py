from pxr import UsdPhysics,UsdGeom
def _joint(stage,root,name):
 p=stage.GetPrimAtPath(root+'/Physics/'+name)
 if not p:raise ValueError('Missing pipettor joint '+name)
 return p
def set_plunger(stage,root,displacement_m):
 q=float(displacement_m)
 if not -.012<=q<=0:raise ValueError('Plunger displacement outside [-.012,0] m')
 UsdPhysics.DriveAPI(_joint(stage,root,'PlungerJoint'),'linear').GetTargetPositionAttr().Set(q)
def set_ejector(stage,root,displacement_m):
 q=float(displacement_m)
 if not -.008<=q<=0:raise ValueError('Ejector displacement outside [-.008,0] m')
 UsdPhysics.DriveAPI(_joint(stage,root,'EjectorJoint'),'linear').GetTargetPositionAttr().Set(q)
def release_tip(stage,root,tip_view=None):
 joint_enabled=_joint(stage,root,'TipAttachment').GetAttribute('physics:jointEnabled')
 result={'joint_enabled_before':joint_enabled.Get(),'runtime_attached':False,'runtime_action':'author_only'}
 if tip_view is not None:
  import omni.usd
  from omni.physics.core import get_physics_simulation_interface
  from isaacsim.core.simulation_manager import SimulationManager as SM
  from pxr import UsdUtils
  simulation=get_physics_simulation_interface()
  stage_id=UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
  attached_stage_id=simulation.get_attached_stage()
  active_view=SM._physics_sim_view__warp
  current_stage_matches=omni.usd.get_context().get_stage()==stage
  tip_paths=[str(path) for path in tip_view.prim_paths]
  active_view_valid=active_view is not None and active_view.is_valid
  result.update(stage_id=stage_id,attached_stage_id=attached_stage_id,
   active_simulation_view=active_view is not None,active_simulation_view_valid=bool(active_view_valid),
   current_stage_matches=current_stage_matches,tip_view_count=tip_view.count,tip_view_paths=tip_paths,
   simulation_interface_type=str(type(simulation)))
  if not current_stage_matches or not active_view_valid:
   raise RuntimeError('Tip release requires the current USD stage and active SimulationManager warp view: '+str(result))
  if tip_view.count!=1 or tip_paths!=[root+'/Tip']:
   raise ValueError('Tip release requires the single-body Tip view: '+str(result))
  tip_view.get_transforms()
  result['tip_view_backend_valid']=True
  result['runtime_attached']=True
 joint_enabled.Set(False)
 result['joint_enabled_after']=joint_enabled.Get()
 if tip_view is not None:
  simulation.flush_changes()
  result['wake_return']=tip_view.wake_up()
  result['runtime_action']='core_flush_changes_then_tip_view_wake_up'
 return result
def set_volume(stage,root,ml):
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
