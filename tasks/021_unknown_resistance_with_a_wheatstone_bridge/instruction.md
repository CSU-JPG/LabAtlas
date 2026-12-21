# Measure unknown resistance with a Wheatstone bridge

The bridge is prewired apart from the red and black leads hanging in the rack. The supply is off. The two ratio arms are both 100 Ω. At balance, the decade box setting gives the unknown resistance.

Either end of a lead can go into its first socket. Remember each plug's starting rack slot so you can return that same plug after the measurement.

Align each pin vertically over its socket and insert it until the plug stays upright and makes stable contact after release. Lift the gripper clear and check that the plug stays in place before moving to the next socket. You can seat the four plugs in any order before switching the output on. Keep all four connected during both adjustments and the wrist reading.

1. Insert one end of the red lead in P1 and release it.
2. Insert the other end of the red lead in P2 and release it.
3. Insert one end of the black lead in Q1, release it and leave it connected through the end.
4. Insert the other end of the black lead in Q2, release it and leave it connected through the end.
5. Press and release Output on the power supply after all four plugs are seated. Confirm that the output is on.
6. Keep the ×1 selector at zero. Use the ×10 selector to bring the galvanometer into a small positive deflection. Let the reading settle.
7. Use the ×1 selector to bring the galvanometer to a stable null while keeping the ×10 setting.
8. At stable null, capture a `right_arm` RGB image that shows all four selector marks. Read the digits and record the resistance in your final response.
9. If the output is on, press and release Output again. Confirm that it is off before cleanup.
10. If you adjusted the ×10 selector, return it to zero. Leave ×1 at the measured setting, or keep its current setting if you did not get a reading.
11. Remove the red plug from P1 and return it to its original rack slot.
12. Remove the red plug from P2 and return it to its original rack slot.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `right_arm` moves with the right wrist. Use `observer` for the galvanometer and `right_arm` for the decade box. Capture `right_arm` RGB while the bridge is still at stable null, with all four selector marks visible in one image.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. A pose inside the listed ranges can still intersect the robot or bench. If that view is unavailable, adjust the distance or angle and try again.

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

- Read the Panda hand pose and gripper opening and the actual joint positions and velocities. Use `robot.fk("right", q)` and `robot.ik("right", pose, seed=q)` with the joint names in `spec["kinematics"]["joint_names"]`. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Set the two finger travel targets in metres with `grippers_m={"right": [left, right]}`. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
