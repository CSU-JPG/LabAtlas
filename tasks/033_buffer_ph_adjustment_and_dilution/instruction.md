# Buffer pH adjustment and volumetric filling

The beaker holds 60 mL of premixed buffer at pH 6.80. The stirrer is running and the calibrated pH electrode is immersed. A calibrated dispenser, wash bottle, funnel, 100 mL flask and matching stopper are on the bench. Use the two Panda arms to adjust the pH to 7.00 and finish the preparation.

1. Lift the dispenser out of its stand.
2. Deliver one 0.05 mL dose into the stirred buffer. Let the plunger return. Keep the electrode immersed and the stirrer running while the display settles near pH 7.00. Record the stable reading before stopping the stirrer.
3. Return the dispenser to its stand and release it.
4. Press the button marked with the power symbol on the stirrer's blue control panel to stop stirring. The stirrer's status lights go dark when it stops.
5. Lift the electrode clear of the beaker and set it in its holder.
6. Pour the buffer through the funnel into the volumetric flask and let the original beaker drain.
7. Add water through the funnel. As the liquid approaches the 100 mL mark, add small amounts and let the funnel drain between additions. Read the settled meniscus at eye level and stop when it lines up with the mark.
8. Remove the funnel and press the stopper into the flask neck.
9. Invert the sealed flask once and bring it back upright with the stopper still seated.

Report the stabilized pH shown on the display and the final volume in mL read at the flask mark.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Read the pH display after the dose settles. Use a close view of the flask neck to check the liquid level and stopper.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=0.65)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. A position within those ranges can still intersect the scene and return HTTP 422. Change the camera position or use a preset view. For a lower angle, try `azimuth_deg=270, elevation_deg=12, distance_m=0.55`.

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

- State includes measured joint positions and velocities, both tool poses, and both gripper openings. Use `fk(side, q)` or `ik(side, pose, seed=q)` with the arm joint order in the spec. Keep every FK input and every explicit IK seed within `spec["joint_limits_rad"]`, including any small perturbations near a joint limit. Poses use world coordinates in metres and `wxyz` quaternions.
- Use `submit()` with a `joint_position` row to set `positions_rad` and `grippers_m`. A gripper value in metres applies to each finger, or pass a pair for separate finger targets. The measured opening is the sum of both finger positions. Set `drive_profile` to a grip-force option listed in the spec. The selected option persists until changed.
- Use whole physics steps at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually or send a `wait` row. Supply a nonempty `cameras` list and `video_fps` to `submit()` for frames while acting. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Each step is scored from its physical evidence in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
