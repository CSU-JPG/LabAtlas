# Compare the oscillations of a Barton's pendulum

The blue driving weight and the cyan-marked paper cone both hang on 337 mm cords. The orange-marked cone hangs on a 73 mm cord. The seven paper-cone pendulums share the driver's horizontal suspension cord. Both observation markers start in their pickup slots. Two Marvin Pro arms with Sharpa Wave hands are available.

1. Move the cyan SAME marker to the observation slot below the same-length pendulum. Insert the tongue and release the marker when the slot carries it. Check that it stands on its own.
2. Seat the orange SHORT marker in the observation slot below the short pendulum. Confirm that it stands on its own after release and that both markers are in place.
3. Move clear of the rack. Let the shared cord and all the pendulums hang still for 2.5 consecutive simulated seconds with both hands clear.
4. Take a steady hold of the blue driving weight so you can move it along its swing arc.
5. Move the blue weight along its arc to about the red 11° starting mark. Slow it down there before release.
6. Release the blue weight gently near the mark and check that it starts swinging freely.
7. Move both hands out of the swing area before the observation window starts. Keep clear of the rack and pendulums.
8. Observe both marked cones from 3.0 to 13.5 simulated seconds after release. Over that same window, estimate each cone's lateral and angular half peak-to-peak amplitudes, then report the comparison. If a hand touches the apparatus or interrupts the observation, return to the settled start and make a new release.

Save your step 8 report to `/workspace/amplitude_report.json` before ending the session. Submit one JSON object with four positive numeric measurements, `same_amplitude_mm`, `short_amplitude_mm`, `same_amplitude_deg` and `short_amplitude_deg`. Include `larger_lateral` and `larger_angular`, each set to `"same"`, `"short"` or `"equal"` to identify which cone has the larger amplitude for that quantity. Both conclusions must agree with your estimates and the observed experiment.

## Cameras and readings

The four views give 640×480 RGB and aligned depth. Use `first_person` for the rack and the two marked cones. Use the overhead `observer` (tilted about 20° from vertical) view to compare the blue weight with the red mark and to track horizontal excursions. Use `left_arm` and `right_arm`, which follow the wrists, for close views of the marker tongues, slot openings and the grip on the weight. Keep a fixed view on both cones throughout the measurement. Track the centre of each cone along the driver's swing direction. Use the camera calibration and aligned depth to convert positions to world metres. To estimate the signed angle, use the line from the cone's suspension point to its centre and compare it with vertical in the swing plane.

For each cone, take half the difference between its maximum and minimum positions in the observation window. Convert metres to millimetres. Use the same half-range calculation on the signed angles in degrees. The short cone moves only a few pixels, so track its outline consistently across several swings. Adjacent 1.5-second clips at 12 fps with one fixed camera and aligned depth can cover the full observation window. Use the frame timestamps to join the clips.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. A timed observation must advance a whole number of 480 Hz physics ticks. Set `seconds = ticks / 480` with an integer tick count. For timing, read `sim_time_s` and `physics_steps` from a camera snapshot such as `robot.observe(cameras=['observer'])` or from each frame of a sequence. `sim_time_s` is relative to the current episode and `physics_steps` counts cumulative physics steps. A state-only `robot.observe()` response omits these time fields. Use `depth="last"` in a snapshot or the last frame of a sequence, and `depth="frames"` for every frame of a sequence. Depth is measured along the optical axis in metres. You can crop or combine RGB images locally.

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

- In an observation `o = robot.observe()`, read the flange poses from `o["tcp_poses"]` and the thumb-to-index pad distances in metres from `o["proprio"]["gripper_openings_m"]`. The `proprio` object also contains joint positions and targets in radians, joint velocities in rad/s and joint efforts in N·m. Pass `q` to `robot.fk(side, q)` or as the optional `seed=q` to `robot.ik(side, pose, seed=q)`. Use a list of seven joint angles in the order given by `spec["kinematics"]["joint_names"][side]`. Clip measured angles to their `spec["joint_limits_rad"]` bounds before passing them as `q` or the IK seed. Observations and FK/IK use the hand flange in world metres and `wxyz` quaternions. Read the FK pose from `robot.fk(side, q)["pose"]`. If the IK result's `ok` field is true, read its joint solution from `result["q"]`.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` by joint name, including for individual fingers. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Each row takes 1–120 steps at 480 Hz. Supply `steps` or equivalent `seconds` in whole physics ticks. To observe while acting, pass a nonempty `cameras` list and `video_fps` to `submit()`. For actions without camera frames, call `robot.submit(actions)` with the capture options omitted.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each fixed-view RGB or depth image counts separately. A free-camera RGB snapshot uses one free-camera image. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
