# Compare liquid levels in communicating vessels

The four open branches share one manifold and contain the same colored water. The stopcock starts closed. The source beaker contains 40 mL, and the receiver starts empty. Use the graduated background to compare all four branches at eye level.

1. Lift the empty receiver about 5 cm above the working surface. Place it upright directly under the drain and release it once its base is supported. Keep the stopcock closed until step 5.
2. Pour the dose through the funnel with the stopcock closed.
3. Set the source beaker down upright in its tray and release it.
4. Move the hands clear. Wait for the four surfaces to settle for two simulated seconds and read all four upper levels.
5. Open the stopcock and let water flow into the receiver.
6. Close the stopcock as the levels approach the 60 mm graduation on the scale behind the tubes.
7. Move the hands clear and observe the second settled levels for two simulated seconds. Read all four levels on the same scale as before. Report how the readings changed and whether the branches settled at a common height.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use the fixed view that shows the graduated background at eye level. Compare all four menisci in the same frame, and check the receiver before opening the valve.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If that orbit returns HTTP 422, choose a different azimuth, a higher elevation, or a greater distance. You can also continue with a fixed camera.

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

- Read both hands' poses and openings and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`. For both calls, pass `q` as a list of joint angles in radians in the order given by `spec["kinematics"]["joint_names"][side]`. An IK pose contains `position_m` in world coordinates and a unit `quaternion_wxyz`. Clip measured angles to their declared `spec["joint_limits_rad"]` bounds before passing them as `q` or the IK seed.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Each step is scored from its physical evidence in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
