# Compare copper sulfate and sand in water

Two cups hold 0.120 g each of anhydrous copper sulfate and quartz sand. Two matching water cups hold 8.00 mL each. Match the cups to the labelled tubes and compare how the two samples behave in water.

1. Transfer the dry copper sulfate to its tube. Keep both tubes seated throughout the experiment.
2. Transfer the dry sand to the other tube. Look for grains at the bottom of each tube and observe both dry samples in the rack for about two simulated seconds before adding water.
3. Add the matching water to the copper sulfate tube. Watch its colour and wait for the dry grains to dissolve before adding water to the second tube.
4. Add the matching water to the sand tube. Watch for any change in the grains and the water above them.
5. Return the cups upright to their starting positions and keep the tubes seated. Leave both mixtures undisturbed and observe them for about three simulated seconds. Report what happened to the colour and solid material in each tube.

For both dry transfers, keep the pouring lip above the matching tube opening while tipping the cup until its mouth faces down and the grains flow. A tilted cup can still hold the grains against its lower inside wall. Check the receiving tube after you move the cup away.

## Cameras and readings

The single SO-101 arm has three 640×480 views. Use `first_person` to compare the two tubes from the front, `observer` for the overhead view of cup labels and tube openings, and `right_arm` to align the spout and check for occlusion at the wrist.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For these fixed views, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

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

- Read the hand pose and opening and the actual joint positions and velocities. For `robot.fk("right", q)` and `robot.ik("right", pose, seed=q)`, pass `q` as a list of the five arm joint angles in the order of `spec["kinematics"]["joint_names"]["right"]`. Read the angles by name from the observation's `proprio["joint_pos"]` and keep them within `spec["joint_limits_rad"]`. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name, including the revolute gripper. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on verified results in the current episode. The final comparison requires a dry observation and valid results for both wet samples. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
