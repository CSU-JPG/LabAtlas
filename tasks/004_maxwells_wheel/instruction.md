# Observe the first rebound of a Maxwell wheel

The wheel starts suspended on its retaining pin with two equally wound cords. Use the white mark on the rim to track rotation. Use the graduated scale and its two cursors to compare axle heights.

1. Move the upper cursor until its triangular pointer tip is level with the center of the starting axle.
2. Align the lower cursor's pointer tip with the mark for the fully unwound position. With both hands clear of the scale, confirm that the upper pointer still lines up with the axle centre and the lower pointer with its mark before pressing the release.
3. Leave the scale, press the remote release from outside the wheel’s path, and keep the pin retracted throughout the first descent and rebound. Release the control after the wheel has started descending again and its rim is clear of the pin's path. Leave both scale cursors fixed while observing the wheel.
4. Observe the first low point and note the direction of rotation as the axle changes direction. Keep the wheel free.
5. Follow the first rebound until the wheel starts descending again. Compare the rebound height with the start. Record the starting axle height, the first low point and the first rebound peak on the same scale, and describe what happened to the cords.
6. Return the upper cursor to its starting position.
7. Return the lower cursor to its starting position.
8. Withdraw both hands with the cursors left in place.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the elevated view for checking the pin and hand clearance. `left_arm` and `right_arm` move with the left and right wrists. Use a fixed time sequence that includes the rim mark, axle and height scale. Observe the first low point and rebound before moving the cursors.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. For a time-stamped snapshot without images, read `robot.observe(cameras=[])['sim_time_s']`. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If the request returns HTTP 422, try another allowed angle or distance, or use a fixed camera.

The cursor tips and axle sit at different depths in the main view. Compare their heights at the scale or use aligned depth and the calibration from the same frame to compare world Z coordinates. Use the tip of the triangle and the center of the axle end for the upper comparison.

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

- Read both palm poses, the thumb-to-index link distances and the actual joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass a list of six joint angles in radians in the order in `spec["kinematics"]["joint_names"][side]`. Clip measured angles to `spec["joint_limits_rad"]`. An IK pose uses `position_m` and `quaternion_wxyz`, as in `robot.observe()["tcp_poses"][side]`. When IK returns `ok: true`, zip the ordered arm joint names with `result["q"]` to make the joint targets.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Set the Shadow hand joints by their individual names. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Keep interpolated waypoints within the declared joint limits. Use `steps` or `seconds` aligned to the 480 Hz physics clock. Use `cameras` and `video_fps` on `submit()` to watch while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
