# Prepare a sodium chloride stock and dilution

Use the balance and graduated cylinders to make a 6% sodium chloride stock by mass, then dilute half of it to 3% by mass. Finish by placing the two solutions in their matching labeled bottles and describe what you prepared.

1. Tare the balance with its empty weighing boat. Open the salt bottle.
2. Scoop salt into the boat and let the 3.00 g balance reading settle for three simulated seconds.
3. Transfer the weighed salt from the boat into the stock beaker. Close the salt bottle.
4. Measure 47 mL of water in the water cylinder. Read the settled meniscus with the cylinder upright.
5. Add the measured water to the stock beaker and stir to dissolve the salt.
6. Measure 25 g of stock using the stock cylinder. This corresponds to about 24 mL. Read the settled meniscus with the cylinder upright.
7. Transfer the measured stock to the dilution beaker.
8. Measure 25 mL of water in the water cylinder. Read the settled meniscus with the cylinder upright.
9. Add that water to the dilution beaker and stir to mix.
10. Transfer each finished solution into its matching upright bottle. Seat both stoppers, release them and leave the bottles still to observe the products.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use the scale display for the salt and read the bottom of the cylinder meniscus at eye level. Check both bottle labels before filling and both stoppers after seating.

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

For each gripper, set the outward travel of both fingertips with `grippers_m={side: [travel, travel]}`. The reported opening includes the gap at zero travel.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
