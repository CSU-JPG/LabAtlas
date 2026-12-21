# Thermal cycler dummy-tube handling

The instrument starts with its lid open. Two sealed dummy tubes, A and B, sit in the rack. Use the two Panda arms to load them, run the built-in equipment demo and return them to the rack. The left gripper has narrow fingertips fitted. Choose how to use the arms.

1. Place dummy tube A in block well A1 and release it.
2. Place dummy tube B in block well A2 and release it. Confirm with a wrist view that its cap is level with the cap of the seated A tube.
3. With the lid still fully open, use a wrist view to check that both released tubes are centered in their wells and upright as well as seated to the same depth. Let the tubes settle, then close the lid and let it settle.
4. Once the lid has settled and both tubes are seated and released, touch the green Run button with a fingertip to run the built-in demo. Lift the fingertip clear of Run between presses. If the display stays on Saved Protocols after a retry, reopen the lid and recheck each tube's seating before closing and trying again.
5. Wait for the display to show READY TO OPEN, then open the lid fully and let it settle.
6. Move A from well A1 to its marked return slot H1 and release it.
7. Move B from well A2 to its marked return slot H5 and release it.
8. Close the lid again after both tubes are back in the rack.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view for locating the labelled wells and rack slots. `left_arm` and `right_arm` move with the left and right wrists. Use the row nearest the screen. Standing at the screen side and looking toward the hinge, A1 is the leftmost well in that row and A2 is the next well to its right. Use a wrist view to check the well and rack positions. Use the equipment display for Run and READY TO OPEN.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth in a snapshot or the last frame of a sequence, and `depth="frames"` includes it at every frame of a sequence. Read the depth record `d` from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned `frames` list. Decode it in metres with `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])`. For world coordinates from wrist depth, use the 3×4 world-to-camera `extrinsic_cv` in the same camera record as the depth. The mount’s `link_T_cam_cv` is a 4×4 camera-to-link transform. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a view returns HTTP 422, change the angle or distance, or use a fixed camera.

## Robot tools

Import `RobotClient` to get the joint limits, action options and calibrated cameras from `robot.spec()`. The example saves one RGB snapshot as `view.png` in your working directory. Open that file to inspect the view.

To advance one physics step without changing targets, call `robot.submit([{"type": "wait", "steps": 1}])`.

```python
from pathlib import Path
from simbench.client import RobotClient

robot = RobotClient()
spec = robot.spec()
camera = spec["default_cameras"][0]
snapshot = robot.observe(cameras=[camera])
Path("view.png").write_bytes(snapshot["camera"][camera]["data"])
print(robot.status())
```

- State includes measured joint positions and velocities, both tool poses, and both gripper openings. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass the arm angles as a list in `spec["kinematics"]["joint_names"][side]` order. Read angles by name from `robot.observe()["proprio"]["joint_pos"]` and clamp them to `spec["joint_limits_rad"]` before using them as FK inputs or IK seeds. For IK, use `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world metres and a unit quaternion. Check the IK result’s `ok` field and use `q` for the solved joint angles when `ok` is true. Read the measured tool pose from `robot.observe()["tcp_poses"][side]`.
- Use `submit()` with a `joint_position` row to set `positions_rad` and `grippers_m`. A gripper value in metres applies to each finger, or pass a pair for separate finger targets. The measured opening is the sum of both finger positions. For a fully open gripper, use the exact upper endpoint `spec["gripper_limits_m"][side][1]` as the per-finger target. Choose `gentle`, `steady` or `firm_left` with `drive_profile` to set the finger forces listed in the spec.
- Use whole physics steps at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually or send a `wait` row. Supply a nonempty `cameras` list and `video_fps` to `submit()` for frames while acting. Omit the capture options to execute actions without returning frames. Wait for the display before opening the lid.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
