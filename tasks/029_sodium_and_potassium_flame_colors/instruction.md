# Identify sodium and potassium by flame color

Use the platinum loop, the labelled samples, the spirit lamp and the fixed cobalt glass. Compare each sample flame with the clean loop flame. Report the colours and which observation used the cobalt glass. Return the loop to its rack at the end.

1. Grip the wire loop by its glass handle and lift it from the rack.
2. Heat the clean platinum ring in the outer flame. Aim for about 7 mm to the side of the wick axis and 24 mm above the wick tip. Check the lateral position in the overhead view. Hold the ring steady there for about 1.2 simulated seconds and observe the baseline colour before dipping it.
3. Dip the platinum ring into the sodium sample, keeping the glass handle dry. Heat the ring in the outer flame and observe its colour.
4. Hold the ring in the labelled cleaning solution for at least 1.25 simulated seconds, keeping the glass handle dry. Reheat the ring in the outer flame until the baseline colour returns and stays steady for at least one simulated second.
5. Dip the ring into the potassium sample and heat it in the outer flame. Use `right_arm` to observe its colour through the fixed cobalt glass. Keep the glass handle dry.
6. Set the loop back on the rack, release it and move the gripper away.

## Cameras and readings

The single iiwa arm has three 640×480 views. Use `first_person` for the lamp, samples and rack, `observer` for overhead alignment with the cup mouths and wick, and `right_arm` for the wire ring and the view through the cobalt glass.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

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

- Read the hand pose and opening and the actual joint positions and velocities. For `robot.fk("right", q)` and `robot.ik("right", pose, seed=q)`, pass `q` as a list of seven angles in the order of `spec["kinematics"]["joint_names"]["right"]`. Read joint angles by name from `robot.observe()["proprio"]["joint_pos"]` and keep the inputs within `spec["joint_limits_rad"]`. For IK, pass `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world coordinates in metres and a unit quaternion. The measured pose is in `robot.observe()["tcp_pose"]`.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. For the WSG50, use `grippers_m={"right": [left_travel, right_travel]}` with a nonnegative outward travel per finger. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
