# Distinguish iron(III) from iron(II)

Prepare both labeled tubes from the matching labeled sample cups. Add the same number of drops of the simulated test solution to each tube and compare their colors. Use the loaded scene and record your observation in your final response.

1. Pour the 5 mL iron(III) sample into its matching tube and put the cup back upright in its original place.
2. Pour the 5 mL iron(II) sample into its matching tube and put the cup back upright in its original place.
3. With both tubes prepared, squeeze and release the dropper bulb with its tip in the reagent bottle to draw up enough for six drops.
4. Hold the tip above the iron(III) tube and clear of its rim. Dispense three drops and make sure each reaches the liquid before moving to the second tube.
5. Add three drops of test solution to the iron(II) tube with the tip clear of the rim.
6. Return the dropper upright to its original seat in the reagent bottle and release it. Let the tube colours settle for two simulated seconds, then compare them.

For both samples, position the cup's pouring spout over the matching tube opening before tilting. Keep the cup and gripper clear of the rack through the tilt, and keep the path from the spout to the opening clear of the fingers.

## Cameras and readings

The single Gen3 arm with a WSG50 gripper has three 640×480 views. Use `first_person` to compare both colours, `observer` for the overhead view of the bottle and tube openings, and `right_arm` to align the dropper and see individual drops.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. For a time-stamped snapshot without images, read `robot.observe(cameras=[])['sim_time_s']`. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a free-camera request returns HTTP 422, try another angle or distance within the allowed ranges, or use a fixed camera.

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

- Read the hand's pose and opening and the actual joint positions and velocities. For `robot.fk("right", q)` and `robot.ik("right", pose, seed=q)`, pass a list of angles in radians for `q` and `seed`, in the order in `spec["kinematics"]["joint_names"]["right"]`. Clip measured angles to the bounds in `spec["joint_limits_rad"]`.
- An IK pose uses exactly `position_m` (three world coordinates in metres) and `quaternion_wxyz` (four components of a unit quaternion). This is the format of `robot.observe()["tcp_poses"]["right"]`. When IK returns `ok: true`, zip the ordered joint names with `result["q"]` to make the joint targets.
- Use `side="right"` for the single arm. Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Keep interpolated waypoints within the declared joint limits. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

For the gripper, `grippers_m={"right": [travel, travel]}` sets equal outward travel for both fingertips. Use the bounds in `spec["gripper_limits_m"]["right"]` for `travel`. To open fully, use the upper bound exactly as returned by `spec()`. The reported opening includes the fingertip gap at zero travel.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on verified physical evidence from the current episode. A later step can earn credit when the evidence confirms it, even if a separate earlier step such as returning a sample cup was missed. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
