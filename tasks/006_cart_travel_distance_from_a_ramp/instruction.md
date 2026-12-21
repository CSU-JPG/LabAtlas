# Compare how far a cart rolls from three ramp heights

The cart starts beside the ramp. The support is already locked at 5 cm. Leave it locked until the first run is complete. The gate holds the cart at a repeatable start position. Place the front of the cart just behind the gate with all wheels on the ramp. Each release is complete when the cart rolls freely after you lift the gate. After each release, move both hands at least 10 cm from the ramp and track while you wait for the cart to stop. Measure from the entry to the flat track to the front of the stopped cart. Use either arm.

1. Place the cart behind the seated gate at 5 cm, release the cart and let it rest for two seconds.
2. Lift the gate and let the cart roll freely without pushing it. Move both hands clear of the ramp and track, wait for the cart to stop and record the stopping distance.
3. Pull the locking pin clear, move the support to the 10 cm setting and seat the pin again.
4. Place the cart behind the seated gate at 10 cm, release the cart and let it rest for two seconds.
5. Lift the gate and let the cart roll freely without pushing it. Move both hands clear of the ramp and track, wait for the cart to stop and record the stopping distance.
6. Pull the locking pin clear, move the support to the 15 cm setting and seat the pin again.
7. Place the cart behind the seated gate at 15 cm, release the cart and let it rest for two seconds.
8. Lift the gate and let the cart roll freely without pushing it. Move both hands clear, wait for the cart to stop, then record and compare the three distances.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the overhead view. `left_arm` and `right_arm` move with the left and right wrists. Use the overhead view for the cart and track, and either wrist view to verify the gate and locking pin. Read the final distance from the track marks once the cart stops.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Use `grippers_m` for each finger's travel in metres. Add `gripper_effort_n` to a position action to set signed feed-forward effort per side in newtons. Negative effort closes the gripper. It holds until changed. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the 480 Hz physics clock. Set `cameras` and `video_fps` on `submit()` to watch while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. At each height, release from the locked setting. If the cart moves out of its starting position before you lift the gate, put it back behind the gate and let it settle. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
