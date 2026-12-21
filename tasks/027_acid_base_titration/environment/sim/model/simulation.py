import json

import numpy as np
from pxr import PhysxSchema, Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from . import configuration as C, robot, scene
from .process import TitrationProcess

CURRENT = None


async def stop(runtime=None):
    global CURRENT
    if runtime is None:
        runtime = CURRENT
    import omni.kit.app
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.simulation_manager import SimulationManager as SM
    app_utils.stop(commit=False);await omni.kit.app.get_app().next_update_async()
    assert app_utils.is_stopped() and SM.get_physics_simulation_view() is None
    if runtime is not None:
        owned=[runtime.get('robot_view'),*runtime['body_views'].values()]
        for wrapper in owned:
            if wrapper is not None:wrapper._deregister_callbacks()
        if runtime.get('process') is not None:
            monitor = getattr(runtime['process'], 'wash_contacts', None)
            if monitor is not None: monitor.close()
            mass_model=getattr(runtime['process'],'mass_model',None)
            if mass_model is not None:mass_model.views=None
            runtime['process'].close_tip_monitor()
            runtime['process'].views.clear()
        runtime['robot_view']=None;runtime['body_views'].clear()
    CURRENT=None



async def _new_stage(path=None):
    import omni.usd,omni.kit.app
    await stop(CURRENT);ctx=omni.usd.get_context()
    if ctx.get_stage() is not None:await ctx.close_stage_async()
    await omni.kit.app.get_app().next_update_async()
    if path is None:await ctx.new_stage_async()
    else:await ctx.open_stage_async(str(path))
    for _ in range(8):await omni.kit.app.get_app().next_update_async()
    return ctx.get_stage()



async def _start(stage, meta):
    wash_profile = None
    if meta.get('single_round'):
        tool_path = meta['objects']['Pipettor']['path'] + '/Pipettor'
        attachment = UsdPhysics.FixedJoint.Get(stage, tool_path + '/Physics/TipAttachment')
        # Model a press fit that releases under overload. The force follows the
        # related task's 12 N press fit, with a 10 mm bending lever arm.
        attachment.CreateBreakForceAttr(12.)
        attachment.CreateBreakTorqueAttr(.12)
    # Native wash squeeze forces must be reported from the first physics step.
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(
        meta['objects']['WashBottle']['body'])).CreateThresholdAttr(0.)
    # Inventory mass is authored while stopped, before the very first PhysX step.
    from .liquid_mass import prepare_initial_mass
    liquid_mass_model=prepare_initial_mass(stage,meta)
    # Geometry edits must precede PhysX/tensor view creation.
    if not meta.get("authored_apparatus", False):
        from .material_visuals import correct_nozzle_clearance
        correct_nozzle_clearance(stage,meta['objects']['Pipettor']['body'])
    import omni.kit.app,carb
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from isaacsim.core.experimental.prims import RigidPrim
    settings=carb.settings.get_settings();SM.switch_physics_engine('physx');SM.set_device('cpu');SM.enable_fabric(False)
    settings.set('/app/player/playSimulations',True);app_utils.play(commit=False);await omni.kit.app.get_app().next_update_async();settings.set('/app/player/playSimulations',False)
    assert SM.get_physics_simulation_view() is not None
    view=robot.create_view(meta['robot'])
    bodies={name:RigidPrim(item['body']) for name,item in meta['objects'].items() if stage.GetPrimAtPath(item['body']).HasAPI(UsdPhysics.RigidBodyAPI)}
    # Include every independent dynamic tool part, not only vessel roots.
    known={item['body'] for item in meta['objects'].values()}
    additions={'PipettorPlunger':meta['objects']['Pipettor']['path']+'/Pipettor/Plunger','PipettorEjector':meta['objects']['Pipettor']['path']+'/Pipettor/Ejector','PipettorTip':meta['objects']['Pipettor']['path']+'/Pipettor/Tip','IndicatorButton':meta['objects']['Indicator']['path']+'/Button','BurettePlug':meta['objects']['Burette']['path']+'/Burette/Plug','BuretteStand':meta['objects']['Burette']['path']+'/Stand',**{'Burette'+part:meta['objects']['Burette']['path']+'/SideClamp/'+part for part in ['ClampLeft','ClampRight','ClampFixed']}}
    for name,path in additions.items():
        assert stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI),path
        bodies[name]=RigidPrim(path)
    meta['dynamic_body_paths']={**{name:item['body'] for name,item in meta['objects'].items() if name in bodies},**additions}
    actual={str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPrimAtPath(scene.BASE)) if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetAttribute('physics:rigidBodyEnabled').Get() is not False}
    covered=set(meta['dynamic_body_paths'].values())
    if actual-covered:raise RuntimeError('Untracked apparatus rigid bodies: '+repr(sorted(actual-covered)))
    active={'stage':stage,'meta':meta,'robot_view':view,'body_views':bodies,'process':None,'steps':0}
    active['wash_physics_readback'] = wash_profile
    active['process']=TitrationProcess(stage,meta,C.TASK['experiment'],bodies,liquid_mass_model)
    from .glass_shadows import apply as apply_glass_shadows
    active['glass_shadow_readback']=apply_glass_shadows(stage,meta)
    return active



def step(runtime,steps=1):
    from isaacsim.core.simulation_manager import SimulationManager as SM
    trajectory = runtime.get("trajectory")
    for _ in range(int(steps)):
        robot.gravity_compensate(runtime['robot_view'],runtime['meta']['robot'])
        command = trajectory.command() if trajectory is not None else None
        SM.step(steps=1)
        runtime['steps'] += 1
        if trajectory is not None:
            trajectory.sample(command)
        runtime['process'].advance(scene.DT)



def rigid_pose(body):
    position, orientation = body.get_world_poses()
    return position.numpy()[0].astype(float), Rotation.from_quat(orientation.numpy()[0, [1, 2, 3, 0]])



def transform(body):
    position, rotation = rigid_pose(body)
    result = np.eye(4)
    result[:3, :3] = rotation.as_matrix()
    result[:3, 3] = position
    return result



async def prepare_single_round():
    """Assemble the workcell with the titrant, pipette and indicator prepared."""
    from scipy.spatial.transform import Rotation
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.experimental.utils.backend import use_backend
    from isaacsim.core.simulation_manager import SimulationManager

    from . import configuration, scene

    metadata = json.loads(scene.STAGE.with_suffix(".json").read_text())
    if not metadata.get("single_round") or not scene.STAGE.is_file():
        raise ValueError("Missing frozen single-round workcell")
    stage = await _new_stage(scene.STAGE)
    stage.SetEditTarget(stage.GetSessionLayer())
    layout = configuration.TASK["layout"]
    grip = layout["handheld_pipettor"]
    tool_path = metadata["objects"]["Pipettor"]["path"] + "/Pipettor"
    parameters = configuration.TASK["experiment"]
    pipette = metadata["objects"]["Pipettor"]

    print("Initializing native PhysX apparatus", flush=True)
    active = await _start(stage, metadata)
    global CURRENT
    CURRENT = active
    process = active["process"]
    process.tip_air_remaining_ml = 0.
    process.pipettor_interface.set_volume(stage, tool_path, parameters["aliquot_ml"])

    desired = np.eye(4)
    orientation = (Rotation.from_quat(grip["tool_orientation_xyzw"])
                   if "tool_orientation_xyzw" in grip
                   else Rotation.from_euler("z", grip["yaw_deg"], degrees=True))
    desired[:3, :3] = orientation.as_matrix()
    desired[:3, 3] = scene.world(grip["tip_local_m"])
    names = ("Pipettor", "PipettorPlunger", "PipettorEjector", "PipettorTip")
    paths = [metadata["dynamic_body_paths"][name] for name in names]
    tool = RigidPrim(paths)
    tool_indices = {str(path): i for i, path in enumerate(tool.paths)}
    view = active["robot_view"]
    left = metadata["robot"]["arms"]["left"]
    dof_paths = metadata["robot"]["dof_paths"]

    with use_backend("tensor", raise_on_fallback=True):
        print("Preparing native start state for the left hand", flush=True)
        positions = view.get_dof_positions().numpy()[0].copy()
        for number, path in left["joint_paths"].items():
            positions[dof_paths.index(path)] = grip["left_arm_rad"][int(number)-1]
        for name, path in left["hand_joints"].items():
            positions[dof_paths.index(path)] = grip["left_finger_initial_rad"][name]
        targets = positions.copy()
        for name, path in left["hand_joints"].items():
            targets[dof_paths.index(path)] = grip["left_finger_target_rad"][name]
        view.set_dof_positions(positions[None, :])
        view.set_dof_velocities(np.zeros_like(positions)[None, :])
        view.set_dof_position_targets(targets[None, :])
        SimulationManager.get_physics_simulation_view().update_articulations_kinematic()

        print("Preparing native start state for the pipette assembly", flush=True)
        inverse_stowed = np.linalg.inv(transform(active["body_views"]["Pipettor"]))
        poses = np.empty((len(paths), 4, 4))
        for name, path in zip(names, paths):
            poses[tool_indices[path]] = desired @ inverse_stowed @ transform(active["body_views"][name])
        orientations = np.roll(Rotation.from_matrix(poses[:, :3, :3]).as_quat(), 1, axis=1)
        zero = np.zeros((len(paths), 3))
        tool.set_world_poses(positions=poses[:, :3, 3], orientations=orientations)
        tool.set_velocities(linear_velocities=zero, angular_velocities=zero)
    tool._deregister_callbacks()
    print("Native apparatus start state prepared", flush=True)
    pipette["initial_pose_m"] = desired[:3, 3].tolist()
    active["dexterous_joint_targets"] = targets
    return active

