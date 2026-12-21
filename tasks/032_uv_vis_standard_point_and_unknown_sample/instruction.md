# UV–Vis standard curve and unknown sample

The spectrophotometer is set to 525 nm. Blank correction is complete. The first standard, S1, was 10 mg/L and read 0.140 A. The second standard S2 is 20 mg/L and starts in the open sample chamber. Unknown U starts in slot 6. Use the Panda arms to measure both cuvettes.

1. Close the sample chamber over S2.
2. Press and release the measurement button. Keep the chamber closed until the S2 reading appears.
3. Open the lid to remove S2. Wait for the reading before opening if the instrument is measuring.
4. Move S2 into rack slot 2 and release it.
5. Take U from slot 6, insert it into the instrument and release it.
6. Close the chamber over U.
7. Press and release the measurement button again. Keep the chamber closed until the U reading appears.
8. Open the lid to remove U. Wait for the reading before opening if the instrument is measuring.
9. Put U back in slot 6 and release it. Leave S2 in slot 2 and the lid open.

Report both measured absorbances. Use the two standard points to estimate the concentration of U.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use wrist views to check cuvette orientation and seating. Read the absorbances from the instrument display before reopening the lid.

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

- State includes measured joint positions and velocities, both tool poses, and both gripper openings. Use `fk(side, q)` or `ik(side, pose, seed=q)` with the arm joint order in the spec. Poses use world coordinates in metres and `wxyz` quaternions.
- Use `submit()` with a `joint_position` row to set `positions_rad` and `grippers_m`. A gripper value in metres applies to each finger, or pass a pair for separate finger targets. The measured opening is the sum of both finger positions. Set `drive_profile` to a grip-force option listed in the spec. The selected option persists until changed.
- Use whole physics steps at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually or send a `wait` row. Supply `cameras` and `video_fps` to `submit()` for frames while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
