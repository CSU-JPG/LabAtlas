# Hooke's law

The 50 g hanging tray is already attached to the spring. Use its unloaded pointer position as the reference. Add the three 50 g masses one at a time to compare the extra load with the increase in spring length.

1. Record the unloaded pointer position. Place one mass at the centre of the tray, release it and move the hands clear. Let the pointer settle and read it against the scale.
2. Stack a second mass on the first and repeat the settled reading with 100 g added to the tray.
3. Stack the third mass and record the settled reading with 150 g added. For each added load, report the increase in spring length in millimetres using the unloaded pointer position as zero.
4. Unload the tray. Return the three masses to separate pockets in the storage box, release them and check that the pointer returns to the starting reading.

After releasing each added mass, keep both hands clear and leave the stack undisturbed for at least two simulated seconds before recording the settled reading.

Keep the palm and fingers clear of the hanger crossbar and rods when approaching the stack and withdrawing the gripper. Contact with the hanger moves the tray and can dislodge the masses.

## Cameras and readings

The two Panda arms have four 640×480 views. Use `first_person` for the pointer and millimetre scale, `observer` for the overhead view of the tray centre and separate storage pockets, and the `left_arm` and `right_arm` wrist views to check the stack while releasing each mass.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth in a snapshot or the last frame of a sequence, and `depth="frames"` includes it at every frame of a sequence. Read the depth record from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned `frames` list. For a depth record `d`, decode its array in metres with `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])` using NumPy. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`.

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

- State includes both arms' tool poses, gripper openings, joint positions, velocities, targets and measured efforts. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass `q` as a list of angles in `spec["kinematics"]["joint_names"][side]` order, within `spec["joint_limits_rad"]`. Read the angles by name from `robot.observe()["proprio"]["joint_pos"]` and clamp measured values to their joint limits before passing them as FK inputs or IK seeds. For IK, use `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world metres and a unit quaternion. Read the measured pose from `robot.observe()["tcp_poses"][side]` and check `ok` in the IK result.
- Send actions with `robot.submit()`. A `joint_position` row can set `positions_rad` per joint and `grippers_m` in metres per finger. Use `steps` or `seconds` corresponding to whole physics steps. Targets hold by default. Set `interpolate="linear"` to move toward a target gradually. A `wait` row keeps the current targets. To observe while acting, pass a nonempty `cameras` list and `video_fps` to `submit()`. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
