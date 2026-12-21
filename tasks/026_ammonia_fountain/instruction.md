# Create and observe the ammonia fountain

This is a simulation. A clamped collection flask has an open neck. Two prepared solid reagents, a scoop, the gas generator and its straight-tube stopper are on the bench. The test strip starts dry beside a wetting dish. The fountain stopper has an orange starter bulb. The inlet tube is out of the water and the stopcock is closed.

1. Use the scoop to transfer the prepared solid from each dish into the gas generator. Watch the solid go through the flask opening and repeat the transfer as needed. Put the scoop down after both transfers.
2. Press the straight-tube stopper into the generator until it is seated, then mix the solids by rocking the flask.
3. Guide the straight outlet into the neck of the inverted flask and hold it steady for about three simulated seconds to collect the invisible gas.
4. Wet the test-strip tip. With the generator outlet still in place, hold the wet tip near the flask neck until the wetted part turns deep blue. This takes about ten simulated seconds. Set the strip aside and withdraw the generator outlet before inserting the fountain stopper. If the strip does not show a clear result, the fountain can still be attempted after collecting the gas and clearing the flask neck.
5. Insert and press the two-hole fountain stopper into the flask neck from below. Release it once it holds.
6. Place the intake tube in the water beaker and release it with the opening below the waterline.
7. With the stopper seated and the intake still underwater, open the stopcock and let go of it before squeezing the starter bulb.
8. Squeeze and release the orange starter bulb. Move your hands clear of the bulb and valve. Keep the valve open and the intake submerged while the jet develops and water collects in the flask. Allow about 25 simulated seconds.

## Cameras and readings

Each view is 640×480. `first_person` is the main view. `left_arm` and `right_arm` move with the left and right wrists. Use `observer` for the flask close-up. Look there for the blue test strip, fountain jet and rising water level. Use the main view to line up the scoop and generator. If a hand blocks the opening, try a free camera from the side to check the pour.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use each frame’s `sim_time_s` for timing. For fixed views, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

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

- Read both hands' poses and openings and the actual joint positions and velocities. FK accepts a list of joint angles in radians. IK takes a pose with `position_m` in world metres and a unit `quaternion_wxyz`. Its optional `seed` is a list of joint angles in the same order as FK. For example, use `names = spec["kinematics"]["joint_names"]["right"]` and `q = [snapshot["proprio"]["joint_pos"][name] for name in names]`. Then call `robot.ik("right", target_pose, seed=q)` and check `ok` before using the returned `q`.
- Send actions with `robot.submit(actions)`. Omit `cameras` for control-only calls. To watch while acting, supply one or more camera names. A `joint_position` row supplies `positions_rad` keyed by joint name. Use `grippers_m` for per-finger travel in metres. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
