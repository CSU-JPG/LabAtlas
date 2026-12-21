# Prepare a measured silicic-acid gel sample

Use the labelled stock, dedicated trim droppers, mixing cup, measuring cylinders, test tube, and rack. Use the bottom of the meniscus for each volume reading. The visible colour change is the cue to stop adding acid.

1. Measure 4.0 mL of silicate stock in its cylinder. Use its trim dropper if needed. Read the settled meniscus with the cylinder upright.
2. Measure 8.0 mL of water in its own cylinder. Read the settled meniscus with the cylinder upright.
3. Transfer both measured portions into the mixing cup and mix them.
4. Measure a 4.5 mL aliquot of the diluted mixture in the sample cylinder and let its meniscus settle.
5. Transfer the measured aliquot from the cylinder into the test tube.
6. Add two drops of indicator and observe the sample turn red before adding acid.
7. Add acid dropwise while agitating the tube. Stop when the red fades.
8. Set the test tube upright in the rack to form a gel. Return the vessels upright to their starting places and give the tube 14 simulated seconds undisturbed before noting the final appearance.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use a close view at eye level for the three cylinder readings. Check the tube colour before and during acid addition and inspect the gel after it sets.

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
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name and optionally `grippers_m` keyed by side. Gripper targets are per-finger travel in metres. The reported opening is the full physical gap. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The endpoint requires a red sample before the color fades, and the gel needs a completed reaction and uninterrupted rest. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
