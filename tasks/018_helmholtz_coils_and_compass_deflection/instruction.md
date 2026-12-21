# Helmholtz coils and compass

Place the compass on the centre mark between the Helmholtz coils. Leave the coil connections in place. Use the selector to compare the compass needle with no coil current and with current in each direction. The current magnitude is 31 mA when the coils are on. Use either Panda arm and its Allegro hand. For each reading, hold the selector in its detent for at least 1.1 simulated seconds after the needle settles.

1. With the selector off, slide the compass onto the centre mark, dial face up. Let it settle and record the needle’s initial reading.
2. Select forward current and wait for the needle to settle. Read the deflection relative to the initial needle reading. Use that same reference for both powered readings.
3. Move the selector into the middle detent and withdraw the finger so it can settle there. Check its position and the 0.0 mA reading, then observe the needle return to its resting direction before selecting reverse current.
4. Select reverse current and read the settled deflection.
5. Return the selector to the middle detent, withdraw the finger and let the needle settle again.

Report the forward and reverse deflections in degrees using the same sign convention. Subtract the initial needle reading from each powered reading and compare the directions and magnitudes.

## Cameras and readings

The two Panda arms with Allegro hands have four 640×480 views. Use `first_person` for the coils, selector, supply panel and needle readings after centering. Use the fixed overhead `observer` view for compass placement. A coil brace crosses the middle of the dial in that view once the compass is centered. The `left_arm` and `right_arm` wrist views help with alignment at the compass rim and selector.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth at the last frame of a sequence or at a snapshot, and `depth="frames"` includes it at every frame of a sequence. Read the depth record from `frame["camera"][cam]["depth"]`, where `frame` is the snapshot or an entry in the returned sequence's `frames` list. You can crop or combine RGB images locally.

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

- State includes each arm’s tool pose, thumb-to-index distal-link distances, joint positions, velocities, targets and measured efforts. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass `q` as a list of seven angles in `spec["kinematics"]["joint_names"][side]` order, within `spec["joint_limits_rad"]`. Read angles by name from `robot.observe()["proprio"]["joint_pos"]`. For IK, pass `pose = {"position_m": [x, y, z], "quaternion_wxyz": [qw, qx, qy, qz]}` with world coordinates in metres and a unit quaternion. The measured pose for an arm is in `robot.observe()["tcp_poses"][side]`. Check `ok` in the IK result.
- Send actions with `robot.submit()`. A `joint_position` row sets `positions_rad` for the arm and finger joints you want to move. Use the individual joint names for finger commands. Use `steps` or `seconds` corresponding to whole physics steps at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually, or send a `wait` row to keep the current targets. To observe while acting, pass a nonempty `cameras` list and `video_fps` to `submit()`. To execute actions without returning camera frames, call `robot.submit(actions)` with the capture options omitted.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
