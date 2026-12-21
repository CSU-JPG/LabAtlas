# Standing waves on a string

The function generator starts in standby and the string is already tensioned. Compare two standing-wave patterns using the frequency knob and the Output/Standby button. Keep the drive amplitude at 4 V peak.

1. While the output is off, turn the frequency knob to about 29 Hz.
2. Press and release Output/Standby.
3. Move both hands at least 30 cm from the string. Once the pattern settles, watch it for about two simulated seconds and count the antinodes.
4. Press and release Output/Standby to switch the output off.
5. While the output is off, turn the frequency knob to about 58 Hz.
6. Press and release Output/Standby again.
7. Move both hands at least 30 cm from the string. Watch the new stable pattern for about two simulated seconds and count its antinodes.
8. Press and release Output/Standby to stop driving the string.
9. Move both hands at least 30 cm from the string and wait for it to stop visibly oscillating.

Report the two frequencies and the number of antinodes you observed at each frequency.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the fixed top-down view. `left_arm` and `right_arm` move with the left and right wrists. Use a fixed view with the full string in frame. Compare several frames and count the regions that move most between stationary nodes. If the string looks still in a short sequence, try a different frame rate and compare again. Read frequency from the generator display.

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

- State includes each arm’s tool pose, thumb-to-index distal-link distances, joint positions, velocities, targets and measured efforts. Call `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the arm joints in the order given by `spec["kinematics"]["joint_names"]`. Poses use world coordinates in metres and `wxyz` quaternions. Check `ok` in the IK result.
- Send actions with `robot.submit()`. A `joint_position` row sets `positions_rad` for the arm and finger joints you want to move. Use the individual joint names for finger commands. Use `steps` or `seconds` corresponding to 1–120 whole physics steps per row at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually, or send a `wait` row to keep the current targets. Set `cameras` and `video_fps` on `submit()` to observe while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Switch the output off and let the string settle even if the pattern did not hold long enough. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
