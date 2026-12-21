# Compare the stability of a floating body

Use the tank, floating body, ballast and angle pointer. Compare a 30 mm sideways displacement of the same ballast at the 211 mm and 100 mm rows.

1. Support the dry hull with both hands, lower it into the water and release it so it floats freely.
2. Check the lower trim weight is locked by nudging it gently in both directions while supporting the floating assembly. Verify that the trim weight stays centred.
3. Centre the ballast on the high row. Clear both hands and read the resting angle once the pointer has settled.
4. Shift the ballast to the 30 mm mark on the high row. Release it, clear both hands and read the settled angle once the pointer has settled.
5. Transfer the ballast to the same 30 mm mark on the low row. Check that the shaft has seated in the groove.
6. Clear both hands and read the settled angle at the low-row mark once the pointer has settled.
7. Return the ballast to the centre of the low row. Clear both hands and read the settled centre angle. Report the four angles in degrees with a consistent sign convention. For each row, subtract its centred reading from its displaced reading.

## Cameras and readings

The two PiPER arms with Revo2 hands have four 640×480 views. Use `first_person` for the tank and angle pointer and `observer` for the overhead ballast offset and hand clearance. Let the pointer stay settled for two simulated seconds with both hands clear before taking each reading. Use the wrist views `left_arm` and `right_arm` to inspect the trim wheel, shaft and grooves.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a free-camera request returns HTTP 422, try a different angle or distance within the allowed ranges, or use a fixed camera.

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

- Read both hands' poses and openings and the actual joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass a list of joint angles in radians for `q` and `seed`. Use the order in `spec["kinematics"]["joint_names"][side]` and clip measured angles to the bounds in `spec["joint_limits_rad"]`.
- For inverse kinematics, pass a pose with exactly `position_m` (three world coordinates in metres) and `quaternion_wxyz` (four components of a unit quaternion). This is the format of `robot.observe()["tcp_poses"][side]`. When the result has `ok: true`, zip the same joint names with `result["q"]` to build the `positions_rad` map for a joint action.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by arm and hand joint name. Keep every target, including interpolated waypoints, within `spec["joint_limits_rad"]`. Measured hand angles can be slightly outside those limits, so clamp a computed target before submitting it. Control the articulated fingers through their named joint targets. The opening reported for a hand is the thumb-to-index distance in metres. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
