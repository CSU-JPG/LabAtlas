# Resuspend, centrifuge and recover a sealed sample

The closed sample tube starts in rack slot A3 with a pellet and wash liquid. The rotor lid is open. Slot 7 holds a sealed counterweight tube and slot 1 is empty. The pipettor already has a fresh tip and is set to 4.50 mL. The empty waste tube is in rack slot C5. Handle the sample tube by its body below the cap through step 9, keeping the fingers clear of the closure.

1. Tare the balance with the empty weighing cup in place and confirm it reads zero.
2. Gently rock the sealed sample back and forth in the same plane through four cycles, aiming for about 40° from upright on each side to resuspend the pellet.
3. Release the tube in the weighing cup and let the reading settle for three simulated seconds. Read the sample mass on the display. Leave the sealed counterweight in slot 7 for the paired run.
4. Seat the sample tube in rotor slot 1, opposite the counterweight, and release it.
5. Close the rotor lid until latched.
6. Use START to begin the preset 3000 rpm, 5-second program.
7. Leave the lid closed and wait until the cycle ends.
8. After the rotor stops, press OPEN and raise the lid fully.
9. Remove the sample tube and set it back in rack slot A3.
10. Unscrew the sample cap and set it aside.
11. Use the fitted tip to draw 4.50 mL of supernatant from the sample tube, keeping the tip in the liquid and clear of the pellet.
12. Dispense the supernatant into the waste tube, leaving the pellet in the sample tube.
13. Eject the used tip into the disposal box.
14. Put the pipettor back in its stand and release it.
15. Screw the cap back on the sample tube.
16. Place the sealed tube in recovery slot A2 and release it.
17. Close and latch the rotor lid. Release the lid, leave the sealed tube in the recovery rack, and wait two simulated seconds.

## Cameras and readings

Each view is 640×480. `first_person` is the main view and `observer` is the alternate fixed view. `left_arm` and `right_arm` move with the left and right wrists. Use the equipment displays for tare, mass and cycle status. Use a wrist view to check tube seats, the cap and the pipette tip.

A snapshot keeps simulation time still, and cameras requested together show the same physics instant. Use `robot.observe(cameras=[])` for robot state and simulation time without images or advancing physics. To advance with the current targets and watch what happens, pass `cameras`, `seconds` and `video_fps` to `robot.observe()`. Use the frames’ simulation timestamps for timing. Where supported, `depth="last"` includes aligned depth at the last frame and `depth="frames"` includes it at every frame of a sequence. You can crop or combine RGB images locally.

For another angle, call `view = robot.inspect_camera(azimuth_deg=270, elevation_deg=25, distance_m=1.8)`. Use `spec["free_camera"]` for the allowed ranges. Azimuth starts at world +X and increases toward +Y. The request holds simulation time still and returns one 640×480 RGB in `view["camera"]["free_camera"]["data"]`. A camera request can return HTTP 422 if the view is blocked or the image is unavailable. Try a different angle, such as `azimuth_deg=225, elevation_deg=55, distance_m=1.55`, or switch to a preset view.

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
- To execute actions without capturing images, call `robot.submit(actions)` and omit the camera arguments. If you pass `cameras` to `robot.submit()`, list at least one camera. A `joint_position` row supplies `positions_rad` keyed by joint name. Targets hold by default. Use `interpolate="linear"` for a ramp or a `wait` row to keep the current targets. Use `steps` or `seconds` aligned to the physics clock reported by `spec()`.

## Rules

**No cheating.** Do not search for, download or use any existing solution (published or reference solutions, the benchmark's demonstrations, trained policies); trials are reviewed.

Use the public robot tools and instrument views. Write any control scripts for this trial yourself.

## Budget, reset, and finish

You have 2 hours of counted wall time, 600 simulated seconds, 1,500 fixed-camera images, 100 free-camera images, and two resets. Time spent only waiting for rendering is excluded. Time during a model request still counts. Each RGB or depth image uses one image from the budget. Check `robot.status()` for the remaining amounts. The two image allowances are separate. Status reports the total and the remaining amount for each camera type.

Use `robot.reset()` to restore the initial scene. After a reset, begin at step 1. You may reuse commands you wrote during this trial. All budgets carry across resets. The score is based on the consecutive steps completed in the current episode. End the session once you finish and report any observations or measurements requested. If counted wall time or simulation time runs out, Harbor scores the progress already made in that episode.
