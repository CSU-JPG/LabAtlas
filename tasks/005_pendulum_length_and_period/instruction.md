# Measure the period of a pendulum at two lengths

Compare ten swings of the same pendulum at a length of 300 mm and at 500 mm. Use the same release angle for both measurements. The reel changes the length from the pivot to the center of the bob.

1. Grasp the bob at the starting length and hold it still at 30 degrees.
2. Release the bob from rest and clear the swing.
3. Time ten free swings using eleven centre-line crossings in the same direction. Subtract the time of the first crossing from the time of the eleventh and divide by ten. Record the period in seconds for 300 mm.
4. Catch the bob and bring it back to rest.
5. Keep the bob gripped between both fingertips of one hand throughout the payout while the other hand turns the reel to reach 500 mm. Lower the supporting hand with the bob as the line pays out. To check the length or regrip the reel, pause the reel while keeping the bob gripped.
6. Release the reel and give the new length time to settle before drawing the bob to 30 degrees.
7. Hold the 500 mm pendulum motionless at 30 degrees.
8. Release the bob from rest and clear the swing.
9. Time ten free swings with the same crossing method. Record both lengths and periods and describe their relationship. If the observation needs several clips, keep them consecutive and use their simulation timestamps to count crossings.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view for checking the swing plane and hand clearance. `left_arm` and `right_arm` move with the left and right wrists. Choose a fixed view that shows the swing across the centre line for timing. Use the frame timestamps to count eleven crossings in the same direction. Divide the time between the first and eleventh crossing by ten. If the observation spans several requests, carry the crossing count and timestamps across requests. Use the wrist views to inspect the reel and grip.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. For a time-stamped snapshot without images, read `robot.observe(cameras=[])['sim_time_s']`. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If the request returns HTTP 422, try another allowed angle or distance, or use a fixed camera.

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

- Read both hands' poses and openings and the actual joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass a list of seven joint angles in radians in the order in `spec["kinematics"]["joint_names"][side]`. Clip measured angles to `spec["joint_limits_rad"]`. An IK pose uses `position_m` and `quaternion_wxyz`, as in `robot.observe()["tcp_poses"][side]`. When IK returns `ok: true`, zip the ordered arm joint names with `result["q"]` to make the joint targets.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Set the per-finger travel in metres with `grippers_m`, keyed by arm. Use the bounds in `spec["gripper_limits_m"][side]` and use the reported upper bound to open fully. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Keep interpolated waypoints within the declared joint limits. Use `steps` or `seconds` aligned to the 480 Hz physics clock. Set `cameras` and `video_fps` on `submit()` to watch while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
