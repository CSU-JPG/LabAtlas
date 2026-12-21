# Compare how iodine changes colour in starch and water

The two labelled cups start empty. The starch and water samplers each contain 5 mL. A third tool dispenses a drop of iodine when fully pressed. Each tool has its own stand.

1. Fully press the starch sampler to dispense its sample into the starch cup.
2. Return the starch sampler to its stand and release it.
3. Fully press the water sampler to dispense its sample into the water cup.
4. Return the water sampler to its stand and release it.
5. Add three drops of iodine to the starch cup. Fully press and release the button for each drop, with the nozzle above the liquid and clear of the cup.
6. Add three drops to the water cup using the same method.
7. Return the iodine dispenser to its stand and release it.
8. Lift the starch cup slightly. Gently move it back and forth while holding it above its mark for five simulated seconds. Keep it mostly upright.
9. Repeat the held mixing motion with the water cup for five simulated seconds. Either cup can be mixed first, once it holds its sample and iodine.
10. Return both cups upright to their marks and release them. Leave them still for three simulated seconds, then compare the colours.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use the wrist views to aim the dispenser without touching the liquids. Use a fixed view to compare both colours after the cups settle.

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

- Read both hands' poses and openings and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the joint names in `spec["kinematics"]["joint_names"]`. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Compare the colours once both samples are prepared and settled. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
