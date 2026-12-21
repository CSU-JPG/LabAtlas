# Prepare 100 mL of saline

The beaker starts with 1.000 g of dry sodium chloride. The wash bottle and the separate water cup contain deionized water. The short-stem funnel starts seated over the empty 100 mL flask. Use the right M6 arm and its dexterous Wuji hand to prepare a uniform saline solution. Use the finished area at the front of the bench for the filled flask.

1. Point the wash bottle nozzle into the beaker, steady your grip on opposite sides of the bottle body, then squeeze to add deionized water to the weighed salt. To add another dose, ease pressure while holding the bottle and squeeze again. Add 40 mL in total and wait for the level to settle.
2. Stir with the submerged glass rod in one direction for at least four turns, until the salt dissolves.
3. Keep hold of the rod and rinse its wetted end in the separate rinsing beaker.
4. Return the glass rod to its upright rest and release it.
5. Pour the main solution through the funnel into the flask.
6. Rinse the original beaker with 4 mL of water and transfer that washing through the funnel.
7. Repeat the 4 mL beaker rinse and transfer the second washing through the funnel.
8. Pour the rod washings through the funnel into the flask.
9. Use the wash bottle to rinse the funnel with a 3 mL dose of deionized water.
10. Bring the liquid to about 5 mm below the mark. This can continue directly from the funnel rinse. Release the wash bottle and let the funnel drain.
11. Let the funnel drain, then lift it out and release it on the second stand.
12. Draw clean water from the separate water cup with the Pasteur dropper. Refill the dropper as needed for the final addition.
13. Add water drop by drop. Stop when the bottom of the meniscus aligns with the mark at eye level. Let the reading settle.
14. Place the stopper into the flask neck and press it in.
15. Keep hold of the sealed flask and make six complete inversions, returning it upright each time.
16. Set the flask upright at the front finished area and release it.

Report the final volume and calculated concentration.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `right_arm` moves with the right wrist. Use `meniscus` to read the bottom of the meniscus across the flask mark. Use `right_arm` to check the funnel, rod and dropper positions.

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

- Observation includes the measured wrist pose, thumb-to-index opening, and the 27 measured joint positions and velocities. Use `robot.fk("right", q)` and `robot.ik("right", pose)`. IK starts from the current measured joint positions by default. An explicit `seed=q` uses the seven arm joints in `spec["kinematics"]["joint_names"]["right"]` order and must fit `spec["joint_limits_rad"]`. Poses use world coordinates in metres and `wxyz` quaternions.
- Send action rows with `robot.submit(actions)`. Pass joint and finger angles in `positions_rad` on a `joint_position` row. Targets hold by default. Use `interpolate="linear"` for a ramp. A `wait` row holds the current targets. Use `steps` or `seconds` aligned to the 240 Hz physics clock.
- The spec lists the aspiration and drop operations available through `tool_control`. They transfer liquid only while the held tool is physically in the correct position. Pass `{"operation": "cancel", "volume_ml": 0}` to cancel the remaining dose. Before lifting for mixing, send `tool_control={"operation": "prepare_mix", "volume_ml": 0}` with the flask upright and supported and your hand clear of it.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. After the main transfer, rinse the beaker with two separate pours. Inversion requires a sealed flask containing saline. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
