# Compare water and sucrose in the polarimeter

The chamber starts empty, with the cover closed. The sealed water tube is on the left saddle and the sucrose tube on the right. The instrument uses sodium D light, 100 mm optical path length, and 20 °C. The sucrose solution is 0.100 g/mL.

1. Open the cover fully so the chamber is accessible.
2. Grip and lift the water tube, keeping it level and preserving its starting end-to-end orientation.
3. Lay the water tube along the chamber's optical axis with the fill cup up. Release it.
4. Close the cover on the seated water tube.
5. After the cover is closed, touch and release Zero on the screen.
6. Keep the cover closed throughout zeroing, which takes five simulated seconds. Record the stabilized blank value.
7. Open the cover again for the exchange.
8. Take the water tube out and release it in its original saddle.
9. Lift the sucrose tube. Keep it level and preserve its starting end-to-end orientation.
10. Set the sucrose tube in the same chamber seat with the fill cup up. Release it.
11. Close the cover on the seated sucrose tube.
12. Press and release Start on the screen with the cover closed.
13. Withdraw from the screen. Keep the cover closed through the five simulated seconds of measurement. When the sucrose reading stabilizes, report both readings in degrees and subtract the water blank from the sucrose reading.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view to check alignment along the optical axis. `left_arm` and `right_arm` move with the left and right wrists. Before lowering a tube, use the top-down view to align the two metal end rings over their respective V supports, along the optical axis. Use a wrist view to keep the fill cup upright as you lower the tube and open the fingers. Check the alignment again after withdrawing the hand. The round end rings can remain supported even when the tube has shifted along the axis or the fill cup has rolled to one side. If this happens, lift and reseat the tube while the cover is open. Take both readings from the instrument display.

If the display stays Ready with a dash after touching and releasing Zero, check the tube again. Ready indicates a closed cover and can appear with a tilted or off-center tube. Reopen the cover and reseat the tube if it shifted when you released it, then close the cover and try Zero again.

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

- Read both palm poses, thumb-to-index link distances and measured joint positions and velocities. For `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)`, pass a list of seven joint angles in radians in the order in `spec["kinematics"]["joint_names"][side]`. Clip measured angles to `spec["joint_limits_rad"]`. An IK pose uses `position_m` and `quaternion_wxyz`, as in `robot.observe()["tcp_poses"][side]`. When IK returns `ok: true`, zip the ordered arm joint names with `result["q"]` to make the joint targets.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Set the LEAP fingers by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Keep interpolated waypoints within the declared joint limits. Use `steps` or `seconds` aligned to the 240 Hz physics clock. Set `cameras` and `video_fps` on `submit()` to watch while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
