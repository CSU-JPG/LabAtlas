# Observe the two-color luminol reaction

This is a simulation. The small amber cup on the left holds 0.05 g of luminol powder. The clear preparation beaker on the magnetic stirrer starts with a dry mixture of sodium hydroxide, pyrogallol and potassium carbonate, plus a stir bar. The water, formalin and hydrogen peroxide start in separate cylinders. The large reactor already contains its initial mixture. In the starting overhead view, water is the lowest of the three loose cylinders, formalin is the highest, and hydrogen peroxide is the farthest right. Return each container to its starting place when a step asks you to return it.

1. Pour the luminol powder from the amber cup into the preparation beaker. Return the amber cup upright and release it.
2. Pour the premeasured 40 mL of water into the preparation beaker. Check that the water collects in the beaker. Return the cylinder upright and release it.
3. Press and release the power button on the stirrer’s blue panel to start stirring. Once the luminol has dissolved, press and release it again to stop.
4. Pour the premeasured 10 mL of formalin into the preparation beaker. Return the cylinder upright and release it.
5. Pick up the preparation beaker and pour the mixed solution into the large reaction beaker. Check that the liquid collects inside it. Place the preparation beaker back upright on the stirrer and release it.
6. Pour the premeasured 40 mL of hydrogen peroxide into the reactor. Start timing when the peroxide first enters the reactor. Return the cylinder upright and release it.
7. Move both hands clear and watch the reactor through the colour change, foaming and late fade. This takes about a minute and a half of simulation time from the start of the peroxide pour. Report the colours in order and when the foam appeared.

## Cameras and readings

The dual-arm workcell has four preset views at 640×480. `first_person` is the main view. `left_arm` and `right_arm` move with the left and right wrists. Use `observer` for the overhead bench view. Watch the reactor with the main view or a closer free-camera view.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Collect the long reaction in short sequences and use each frame’s `sim_time_s` for timing. For fixed views, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For depth localization, each frame supplies a 3×3 `intrinsic_cv` and a 3×4 `extrinsic_cv` that maps world coordinates to camera coordinates. Append `[0, 0, 0, 1]` before inverting the extrinsic matrix. Read the depth array using the returned `dtype` and `shape`. Values are optical-axis distances in metres, with zero marking invalid pixels.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a view is rejected because the camera intersects the scene, try a higher or more distant angle.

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

- Read both hands' poses and openings and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the joint names in `spec["kinematics"]["joint_names"]`. Each TCP is the hand mount. Poses use world metres and unit wxyz quaternions. IK seeds must be within the arm's declared joint limits. Clip measured positions to those limits if you use them as a seed.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Use the finger joint names in `spec["joint_limits_rad"]` to control both articulated hands; openings report the distance between the thumb and index fingertips. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image from a preset view uses one fixed-camera slot. Each in-range free-camera request uses one free-camera slot, even if that angle is rejected. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. A reset may take several minutes while the cameras warm up. Wait for it to return, then begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. Keep the preparation and addition sequence shown above. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, the episode ends.
