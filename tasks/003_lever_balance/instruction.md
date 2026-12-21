# Demonstrate lever balance with two hanging masses

The lever starts level with a 20 cm hanger on the left and a 10 cm hanger on the right. Two masses are on the base, labeled 50 g and 100 g. Keep both hangers at their marked positions.

1. Support the lever as needed and lift the 50 g mass off the base.
2. Hang the 50 g mass on the left 20 cm hanger and release it.
3. Withdraw both hands. Let the lever move freely for two seconds and observe the tilt.
4. Support the beam and bring it back to level before lifting the second mass. Keep the left mass hooked and wait until the supported beam is steady.
5. Lift the 100 g mass off the base.
6. Hang the 100 g mass on the right 10 cm hanger and release it.
7. Withdraw both hands and watch the free beam for three seconds. Describe how its position changes with the second mass. Compare the two moments about the pivot using each mass and its hanger distance. Calculate each moment as mass × gravitational acceleration × distance from the pivot.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view for checking the load arms against the scale. `left_arm` and `right_arm` move with the left and right wrists. Keep the beam and both hangers in one fixed view during the tilt and balance observations. Use a wrist view to confirm each hook goes through its eye.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth in a snapshot or the last frame of a sequence, and `depth="frames"` includes it at every frame of a sequence. Read the depth record `d` from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned `frames` list. Decode it in metres with `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])`. For world coordinates from wrist depth, use the 3×4 world-to-camera `extrinsic_cv` in the same camera record as the depth. The mount’s `link_T_cam_cv` is already a 4×4 camera-to-link transform. You can crop or combine RGB images locally.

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

- Read both hands' poses and openings and the actual joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass the arm angles as a list in `spec["kinematics"]["joint_names"][side]` order. Read angles by name from `robot.observe()["proprio"]["joint_pos"]` and clamp measured values to `spec["joint_limits_rad"]` before using them as FK inputs or IK seeds. For IK, use `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world metres and a unit quaternion. Check the IK result’s `ok` field and use `q` for the solved joint angles when `ok` is true. Read each arm’s measured pose from `robot.observe()["tcp_poses"][side]`.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Use `grippers_m` for the travel of each finger in metres, keyed by side. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`. For camera frames during actions, pass a nonempty `cameras` list and `video_fps`. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
