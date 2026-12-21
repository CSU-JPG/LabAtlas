# Measure the density of a solid by water displacement

A dry metal sample with a line and lifting ring sits on its tray. The supply beaker contains 30 mL of water. The graduated cylinder and waste beaker are empty.

1. Tare the empty balance.
2. Place the dry sample near the center of the pan, leave the lifting ring off the pan and move the hands clear. Wait for the reading to settle, then keep it steady for two simulated seconds and record it.
3. Pour the 30 mL supply of water into the graduated cylinder.
4. Put the empty supply beaker back in its starting position and release it.
5. Give the water two simulated seconds to settle and read the initial volume.
6. Lift the sample by its ring. Suspend it fully underwater without resting it on the bottom or touching the water with the fingers.
7. Keep the same water in the cylinder. Hold the sample suspended with a steady surface for two simulated seconds, then read the new volume.
8. Put the sample back in the tray and release it. Use the two readings and the mass to calculate density.
9. Pour the water from the cylinder into the waste beaker.
10. Return the cylinder upright to its starting position and release it.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use the balance display for mass. Compare the two menisci at eye level and use a wrist view to check that the sample hangs freely.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The displaced reading requires comparable water levels before and during immersion. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
