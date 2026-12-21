# Measure how pump speed changes water delivery

The pump line is primed with colored water, the outlet is fixed, and both cylinders start empty. A starts closer to the pump, in line with the outlet; B starts farther to the left in the main view. Use the speed dial and start button for two 20-second runs. Read the bottom of the meniscus at eye level.

1. Place cylinder A upright below the outlet and release it.
2. Use the dial to select about 60 rpm.
3. Press and release the start button for the first 20-second run with A under the outlet.
4. Keep A in place and move both hands away from the outlet. Wait for the pump to stop and the last drops to land, then read the volume in A.
5. Move A to the readout position and release it upright. Place its base center 13.2 cm behind the point directly below the outlet, toward the rear of the bench and along the same front-to-back line.
6. Put empty cylinder B in the same outlet position and release it.
7. Use the dial to select about 120 rpm.
8. Press and release the start button for the second 20-second run with B under the outlet.
9. Keep B in place and move both hands away from the outlet. Once the pump stops and the last drops land, read B. Report the two settled volumes in mL, their difference, and which run delivered more.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view for alignment under the outlet. `left_arm` and `right_arm` move with the left and right wrists. Watch the pump display while adjusting the dial. Facing the panel, turn the dial counterclockwise to increase the setting and clockwise to decrease it. Use a wrist view for the speed dial at the upper right of the pump panel and the Start button directly below the dial, at the top of the triangular group of three small keys. After releasing Start, withdraw the hand clear of the pump panel. Keep both hands clear of the panel while checking the countdown and reading the stationary meniscus at eye level. Use a view that shows the outlet and cylinder during each run.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Watch a run in short segments. If an observation times out, check the current simulation timestamp and display before advancing again, since the simulation may have continued. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. Read the depth record `d` from `frame["camera"][cam]["depth"]`, then decode it in metres with `np.frombuffer(d["data"], dtype=d["dtype"]).reshape(d["shape"])`. Use the 3×4 world-to-camera `extrinsic_cv` from the same camera record for depth measurements in world coordinates. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a view returns HTTP 422, change the angle or distance, or switch to a fixed camera.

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

- Read both palm poses in `robot.observe()["tcp_poses"]`, along with the thumb-to-index link distances and actual joint positions and velocities. For `robot.fk(side, q)` or `robot.ik(side, pose, seed=q)`, pass the arm angles as a list in `spec["kinematics"]["joint_names"][side]` order. Clamp the input angles to the corresponding `spec["joint_limits_rad"]` before passing them as FK inputs or IK seeds. For IK, pass `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` using world metres and a unit quaternion. Check the result's `ok` field before using the solved angles in `q`.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Set Wuji finger joints by name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the 120 Hz physics clock. Set `cameras` and `video_fps` on `submit()` to watch while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
