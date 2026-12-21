# Compare floc settling in two jars

The JLT 6 has two high-form beakers containing the same kaolin suspension. The control already contains its 2 mL water addition. The small cup holds 2 mL alum solution. The test jar starts in the forward loading position, and the paddle over it starts raised.

1. Grip the small cup below its rim, leaving the spout clear. Lift it above the test jar's rim before tilting. Keep a secure grip and pour from above the rim down the inside wall. When the flow stops, move the cup clear of the jar rim before turning it upright.
2. Set the empty small cup back upright and release it.
3. Move the test jar to the center of its numbered station.
4. Lower the raised paddle to working height.
5. Move clear of the paddles and press SET to start the mixing program.
6. Keep the paddles in the jars. Start timing when both reach 120 rpm. After five simulated seconds at that speed, press Speed Down to begin the reduction. Use frame timestamps to measure the interval.
7. Lower the setting to 30 rpm. A tap changes the setting by 1 rpm, and holding Speed Down repeats the change. Watch the display and release the button at 30 rpm. The mixer stops automatically after about 10 seconds at slow speed.
8. Wait for the two paddles to stop.
9. Leave both jars undisturbed for 5 seconds with the paddles at working height. Watch the settling.
10. Lift either paddle until it locks in its raised position, then release it.
11. Lift the other paddle to its raised lock and release it.
12. Turn on the instrument's observation backlight.
13. Withdraw the hands. Describe the difference in supernatant and sediment between samples.

## Cameras and readings

The two Tianji M6 arms with Wuji hands have four 640×480 views. Read the mixer display and compare the backlit jars in `first_person`. Use overhead `observer` to check the station centres and the wrist views `left_arm` and `right_arm` for the cup lip, buttons and paddle latches.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth in a snapshot or the last frame of a sequence, and `depth="frames"` includes it at every frame of a sequence. Read the depth record `d` from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned `frames` list. Decode its array in metres with NumPy using `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])`. For world coordinates from wrist depth, use the world-to-camera `extrinsic_cv` in the same camera record as the depth. You can crop or combine RGB images locally.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by arm or finger joint name. Use optional `velocity_rad_s` only for joints listed in `spec()["joint_velocity_limits_rad_s"]`. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`. For camera frames during actions, pass a nonempty `cameras` list and `video_fps`. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

- Use the optional `drive_profile` in a joint action to select a hand’s dose-cup grip or gentle setting. The dose-cup grip raises the stiffness of that hand’s thumb and index drives gradually. Check the available names in `spec["actions"]["joint_position"]["drive_profile"]`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on verified physical evidence from the current episode. Some later steps can earn credit independently when the evidence confirms them. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
