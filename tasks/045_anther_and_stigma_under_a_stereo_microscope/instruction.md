# Compare anther and stigma under the stereomicroscope

The microscope is already illuminated at the working magnification. Two specimen pans sit on the bench. Use the same lighting and magnification for both specimens, and adjust focus with the physical knob.

1. Lift the anther pan by its edge and set it down on the glass stage.
2. Center the anther and check that it is sharp on the monitor. Adjust the focus knob if needed.
3. Withdraw and watch the steady view for at least 1.3 simulated seconds. Note the shape of the anther and where the pollen is visible.
4. Return the anther pan upright to its starting position and place the stigma pan on the glass stage. You can continue with the stigma if the anther view is unclear.
5. Center the stigma and check that its surface is sharp. Adjust the focus knob if needed.
6. Withdraw and observe the steady view for at least 1.3 simulated seconds. Describe the shape and surface of the stigma you can see, and compare it with the anther.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use `first_person` to inspect the live microscope monitor. Use `observer` and the wrist cameras to locate the specimen pan and focus knob.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Use `grippers_m` for per-finger travel. Optional `gripper_effort_n` sets signed grip effort by side, with negative effort closing and retained until changed. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
