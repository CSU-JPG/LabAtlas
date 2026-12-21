# Converging lens on an optical bench

Use the optical rail to form a real image of the illuminated object. The converging lens has a focal length of 100 mm. Read distances on the rail from the object plane to the lens and from the lens to the screen. Use the Panda arm and its Allegro hand.

1. Briefly press and release **ON/OFF**. The rear status lamp shows green when the source is powered. Then press and release **LED Group** to light the emitters. Holding ON/OFF for 2 simulated seconds while powered shuts the source off and shows red on the rear status lamp.
2. Set the object-to-lens distance to 150 mm and let the carriages settle.
3. Slide the screen until the first image is sharp. Record the object distance, image distance and the orientation and size of the image.
4. Set the object-to-lens distance to 200 mm and let the carriages settle.
5. Find the sharp image for the new lens position and record the same observations.
6. Move the hand clear of the rail and observe the sharp second image for two simulated seconds with the source still on.

Report the two measured image distances and describe how the image changed when the object-to-lens distance increased.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the top-down view. `right_arm` moves with the right wrist. Use `screen` for image sharpness and size. Use the fixed bench views for the rail scale and the wrist view to check contact with a carriage.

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

- State includes each arm’s tool pose, thumb-to-index distal-link distances, joint positions, velocities, targets and measured efforts. For `robot.fk("right", q)` and `robot.ik("right", pose, seed=q)`, pass a list of seven joint angles in radians for `q`, in the order in `spec["kinematics"]["joint_names"]["right"]`. Clip measured angles to `spec["joint_limits_rad"]`. An IK pose uses `position_m` and `quaternion_wxyz`, the same fields as `robot.observe()["tcp_poses"]["right"]`. When IK returns `ok: true`, zip those joint names with `result["q"]` to form joint targets.
- Send actions with `robot.submit()`. A `joint_position` row sets `positions_rad` for the arm and finger joints you want to move. Use the individual joint names for finger commands. Use `steps` or `seconds` corresponding to whole physics steps at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually, or send a `wait` row to keep the current targets. Keep intermediate joint targets within the declared limits. Set `cameras` and `video_fps` on `submit()` to observe while acting.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score counts each validated step independently in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
