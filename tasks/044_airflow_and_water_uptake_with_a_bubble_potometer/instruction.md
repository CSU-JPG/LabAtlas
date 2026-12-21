# Compare potometer readings with and without airflow

The potometer bubble moves as the shoot takes up water. Use the stopcock to reset it, the countdown timer to keep both measurements the same length, and fan setting 1 for the airflow condition.

1. Open the stopcock and wait for the bubble to return to the start line.
2. Close the stopcock so the bubble stops moving toward the start line. With the fan off, start the 30-second timer.
3. Move the gripper out of the area above the capillary scale. Use a fixed camera to read the still-air displacement when the timer finishes.
4. Reset the bubble and close the stopcock again. You can continue if you missed the still-air reading.
5. Turn the fan to setting 1 and wait for the airflow to settle before resetting the bubble again.
6. With airflow on, reset the bubble again, close the valve, and start the same timer.
7. Move the gripper out of the area above the capillary scale and keep the apparatus in place until the airflow reading is ready. Switch the fan off after recording it. Compare the two displacements if you recorded both.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view. `right_arm` moves with the right wrist. Use a fixed view of the capillary scale before and after each timed run. Use the timer display to tell when to take the final reading.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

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

- Read the right tool pose and gripper opening and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the joint names in `spec["kinematics"]["joint_names"]`. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. The angular `finger_joint` closes the gripper as its target increases. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
