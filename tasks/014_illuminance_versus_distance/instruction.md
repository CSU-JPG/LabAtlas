# Measure how illuminance changes with distance

The meter starts in one gripper of a mobile dual-arm R1. Use the holders at 0.90 m and 1.80 m from the lamp. Keep the lamp at its initial 10 W and make both readings with the entire curtain closed across the rail. The near and far dock centres in world (x, y) metres are (−2.29, −0.03) and (−1.39, −0.03); face the bench at −90°.

1. Carry the meter to the near dock and stop.
2. Seat the meter in the near holder, point the sensor toward the lamp, and release it.
3. Close the blackout curtain and stop at the near dock. Keep the beam and sensor clear while the display settles, then read it.
4. Open the curtain, retrieve the meter, and carry it to the far dock.
5. Seat and release the meter in the far holder using the same height and orientation.
6. Close the blackout curtain and stop at the far dock. Keep the beam and sensor clear while the display settles, then record the far reading. Report both readings in lux. Subtract the 2 lx dark background from each, then divide the net near reading by the net far reading.

## Cameras and readings

Each view is 640×480. The forward `first_person` shows the rail and curtain. The base-mounted overhead `observer` helps locate docking and the two holders. Use `left_arm` and `right_arm` for the sensor and curtain handle, and read the wireless display after each curtain closure while keeping the light path clear.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth in a snapshot or the last frame of a sequence, and `depth="frames"` includes it at every frame of a sequence. Read the depth record `d` from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned `frames` list. Decode its array in metres with NumPy using `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])`. You can crop or combine RGB images locally.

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

- Read both hands' poses and openings and the actual joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass the arm angles as a list in `spec["kinematics"]["joint_names"][side]` order. Read angles by name from `robot.observe()["proprio"]["joint_pos"]` and clamp measured values to `spec["joint_limits_rad"]` before using them as FK inputs or IK seeds. For IK, use `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world metres and a unit quaternion. Check the IK result’s `ok` field and use `q` for the solved joint angles when `ok` is true. Read each arm's measured pose from `robot.observe()["tcp_poses"][side]`.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`. For camera frames during actions, pass a nonempty `cameras` list and `video_fps`. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

## Mobile base

The base has three steer motors and three independently driven wheels. Set `steer_motor_joint1` through `steer_motor_joint3` in `positions_rad`. To drive a wheel, put its name (`wheel_motor_joint1` through `wheel_motor_joint3`) in both maps, with zero in `positions_rad` and its desired speed in `velocity_rad_s`. A wheel keeps its speed until explicitly updated. Send zero speeds to stop.

```python
wheels = [f"wheel_motor_joint{i}" for i in range(1, 4)]
robot.submit([{"type": "joint_position", "steps": 24,
               "positions_rad": {w: 0.0 for w in wheels},
               "velocity_rad_s": {w: 1.0 for w in wheels}}])
```

Read world metres from `base_x_m` and `base_y_m`, and radians from `base_yaw_rad`, in the observation's `instrument` map. FK and IK use the current position of each arm's mount on the mobile robot. Set finger travel per side with `grippers_m`, in metres, and read the full gap from the observation.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
