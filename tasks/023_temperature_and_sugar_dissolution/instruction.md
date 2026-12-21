# Compare how quickly sugar dissolves in cold and warm water

Both beakers have the same starting water volume. Use the matching sugar portions and the bath timers. Observe the amount of undissolved sugar 15 seconds after each dose first contacts water. Keep the readings for the comparison.

1. Add the cold sample's sugar portion to the cold beaker.
2. Add the warm sample's sugar portion to the warm beaker.
3. Return both scoops to their holders and release them.
4. Set both timers to 10 seconds.
5. Seat both beakers in their matching bath racks in quick succession and release them. Leave both seated for the measurements.
6. Press and release each Start button once, in quick succession, then withdraw the hand.
7. Leave both beakers seated until both countdowns show zero. Use frame timestamps for each sample. Compare the visible residue 15 simulated seconds after that dose first touched water. The bath countdown and the time since the sugar touched water are separate clocks.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` looks straight down at the bench. `right_arm` moves with the right wrist. Use the bath views to check the beakers are seated and the timers have reached zero. Compare the residue at the same elapsed time after each dose first touches water.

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

- Read the hand pose and opening and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the joint names in `spec["kinematics"]["joint_names"]`. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. The Robotiq gripper is driven by `finger_joint` in `positions_rad`, with larger angles closing the fingers. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
