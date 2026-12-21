# Move the sealed P01 carrier

Use the mobile dual-arm Galaxea R1 to move the sealed P01 carrier from the cabinet to the top shelf of the incubator. Wait through the accelerated 24-hour virtual interval and bring the same carrier to the observation outline. Use either arm for the carrier and the other for the door. Keep the lid and plate seated in the carrier.

The robot starts facing the cabinet. The nominal drive positions in world metres and headings in degrees are below. Use the cameras to confirm where the robot and equipment are.

| Position | x | y | Heading |
| --- | ---: | ---: | ---: |
| Cabinet | -1.08 | -1.66 | -90° |
| Door handle | -2.76 | -1.74 | -125° |
| Shelf transfer | -3.295 | -1.898 | -90° |
| W | 1.15 | 0.48 | -90° |
| Observation board | 1.30 | -1.735 | -90° |

At each dock, align the base with the listed position and heading. Confirm the alignment in the cameras, send zero wheel rates and let the base settle before operating the station.

1. Grip both sides of the P01 carrier's grip tab. With the base still parked at the cabinet dock, lift the carrier more than 4 mm clear of the support and keep it within 5° of level before backing out.
2. Carry P01 to the door operating position and keep the carrier within 5° of level.
3. Open the door to about 90° and release the handle while keeping the carrier clear.
4. Place the carrier at the top shelf seat with the plate facing down. Let the shelf take its weight, release it, and withdraw the hand.
5. Close the door, release the handle and let it settle with P01 resting on the shelf.
6. Move to the W waiting position. Keep the door closed while the simulator timer runs. Wait there for 30 simulated seconds before returning to the door.
7. Return to the door dock, reopen the door to about 90° and release the handle.
8. Grasp the same P01 carrier and remove it from the chamber.
9. Close the door with P01 outside and clear of it. Release the handle and let the door settle.
10. Deliver P01 upright to the outlined observation position. Center the carrier within 3 mm horizontally of the outline and within 2° of its heading, with the grip tab facing the aisle. Release the carrier and let it settle on the board for one simulated second. Confirm that the lid remains seated.

## Cameras and readings

Each view is 640×480. Use the forward `first_person` view to locate stations and inspect the open door. The base-mounted `observer` looks down and helps check docking and the door swing. Use `left_arm` and `right_arm` for close wrist views of the handle, shelf and observation outline. Use base odometry to guide docking and use the views to confirm clearance.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. For fixed cameras, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. If a free-camera request returns HTTP 422, try another orbit or use one of the preset views.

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

- Read both hands' poses and openings and the actual joint positions and velocities. Use `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` using a list of joint angles in radians for both `q` and `seed`, in the order given by `spec["kinematics"]["joint_names"][side]`. Clip measured angles to the declared `spec["joint_limits_rad"]` bounds before using them in either call. Poses use world metres and wxyz quaternions.
- Send actions with `robot.submit(actions)`. A `joint_position` row supplies `positions_rad` keyed by joint name. Omit `velocity_rad_s` and `grippers_m` when unused. Use `grippers_m` keyed by side for the per-finger travel limits in `spec()`; observations report the full jaw opening in metres. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

- The wheel joints accept a persistent velocity in `velocity_rad_s`; include the same joint in `positions_rad` with the value `0`. Send zero velocity for each driven wheel to stop. A wait keeps the previously commanded wheel rates. Use steer joints to orient the wheels and torso joints to change arm height. Read `base_x_m`, `base_y_m` and `base_yaw_rad` from the observation’s `instrument` field. The position is in world metres and yaw is in radians.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
