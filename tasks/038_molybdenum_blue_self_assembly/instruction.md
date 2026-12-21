# Produce and observe the molybdenum-blue reaction

The bench has a beaker with liquid and undissolved crystals, a glass stirrer in its holder, a zinc-granule cup, a clamped reaction tube and an acid dropper in its bottle. Use either robot arm.

1. Stir the beaker until the crystals dissolve. Seat the stirrer in its holder and release it.
2. Pour the prepared portion of zinc granules into the reaction tube. Put the empty cup back.
3. Pour the dissolved solution into the reaction tube without spilling. Return the beaker and clear the tube.
4. Draw acid into the dropper and add exactly five drops to the tube without dipping the tip into the liquid. Return the dropper to the bottle.
5. Move both hands away from the tube and leave the labware untouched. Watch the blue plume spread from the zinc and look for bubbles. Give the reaction at least 15 simulated seconds to develop.

## Cameras and readings

Each view is 640×480. `first_person` is the main view. `left_arm` and `right_arm` move with the left and right wrists. Use `observer` for the reaction-tube close-up. Look there for the plume and bubbles once the hands are clear.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Use `grippers_m` for per-finger travel in metres. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Prepare the mixture before adding acid and give the active reaction time to develop. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
