# Acid–base titration

Measure the concentration of an unknown acid in one titration. The burette is clamped upright, filled with 0.1000 mol/L standard base, and primed. Its stopcock starts closed. The left hand starts holding the 1–10 mL pipette, which is set to 5.00 mL and has an empty disposable tip fitted. The Erlenmeyer flask closest to the burette contains three drops of phenolphthalein. The open reagent bottle beside that flask contains the unknown acid. Choose how to use the two Panda arms and their Allegro hands.

1. Bring the pipette tip outlet above the center of the acid bottle opening. Check the alignment before lowering the tip into the acid.
2. Press the pipette plunger to the first stop, immerse the tip, and let the plunger return slowly while the tip stays in the acid. Withdraw the tip once the plunger is at rest and the 5.00 mL sample is drawn.
3. Bring the outlet of the loaded pipette tip over the center of the Erlenmeyer flask mouth. Continue when the flask can catch the expelled liquid.
4. Dispense the sample into the Erlenmeyer flask and press through the pipette's second stop to blow out the remaining liquid. Check that the sample is in the flask and the pipette is empty before moving the flask.
5. With the burette stopcock closed, move the Erlenmeyer flask so the burette's delivery tip is above the center of its mouth. Read the initial burette scale before adding any base.
6. Gently mix the sample while adding base, keeping the flask where it can catch the drops. Near the endpoint, add base drop by drop and mix between additions. When the solution is pale pink, close the stopcock and let the colour persist for five consecutive simulated seconds. If the colour fades or you reopen the stopcock, start the observation again when the solution is pale pink and the stopcock is closed. Leave the stopcock closed and read the final burette scale.

Save your measured volume and calculated concentration to `/workspace/titration_report.json` as a JSON object with two positive numbers.

- `base_delivered_ml` is the final burette reading minus the initial reading, in mL.
- `acid_concentration_mol_l` is `0.1000 × base_delivered_ml / 5.00`, in mol/L. The acid and base react in a 1:1 ratio.

## Cameras and readings

All four preset views are 640×480 and provide RGB and aligned depth. Use `first_person` for the arrangement of the burette, acid bottle and flask, and `observer` for the overhead view of the tip, vessel openings and burette drop path. `left_arm` and `right_arm` follow the wrists. Use a wrist view for a close look at the pipette plunger, stopcock, liquid drops and flask colour. Take both burette readings with the stopcock closed. Use a wrist or free camera to put the liquid surface and nearby scale marks in the same close view. Look straight at the scale at liquid-surface height and estimate the reading from the visible graduations.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe()` for robot state without images. To read `sim_time_s` and `physics_steps` without taking images or advancing physics, call `robot.observe(cameras=[])` and read those keys from the returned snapshot. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Each frame reports the current episode's `sim_time_s` and cumulative `physics_steps`. Request `depth="last"` for aligned depth in a snapshot or in the final frame, and `depth="frames"` for every frame of a sequence. Aligned depth is measured along the camera's optical axis in metres. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=30, distance_m=1.0)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. A position within those ranges can still intersect the scene. If a view fails with HTTP 422, try a higher elevation or a greater distance, or use a preset camera.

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

- State includes both arms' wrist poses in `tcp_poses`, thumb-to-index fingertip link distances in metres, joint positions and targets in radians, velocities in rad/s, and measured joint efforts in N·m. Call `robot.fk(side, q)` and `robot.ik(side, pose, seed=q)` with the seven arm joints in the order given by `spec["kinematics"]["joint_names"]`. The observed `tcp_poses` track the mounted Allegro hand (left `base_link`, right `palm_link`). FK returns the Panda `panda_hand` pose, and IK takes a target for that same Panda frame. To set a relative translation target for IK, start from FK at the observed arm joint positions. Poses use world coordinates in metres and `wxyz` quaternions. Check `ok` in the IK result.
- Send actions with `robot.submit()`. A `joint_position` row sets `positions_rad` for the arm and finger joints you want to move. Use the individual joint names for all Allegro finger commands. Optional `velocity_rad_s` gives velocity feed-forward for named joints with advertised limits. Set `steps` or equivalent `seconds` in whole ticks, from 1 to 120 per row at 240 Hz. Targets hold by default. Set `interpolate="linear"` to move gradually, or send a `wait` row to keep the current targets. Use `robot.submit(actions)` to execute without images. To record while acting, pass a non-empty `cameras` list and set `video_fps` as needed. An empty camera list is valid on `observe()` for a state snapshot. Passing it to `submit()` returns HTTP 400 before executing the batch.
- A `joint_position` row may also select `drive_profile` for the left fingers. The three profiles are `normal`, `firm` and `soft`. The selected profile stays in effect until you change it or reset.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image from a fixed view counts separately. Each free-camera RGB snapshot counts against the free-camera allowance. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. If the disposable tip detaches, reset the scene to restore the attachment before drawing or dispensing again. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
