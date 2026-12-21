"""Run the frozen Wheatstone bridge and verify its visible wrist readout."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from simbench.runtime.cameras import recording_settings
from simbench.workcell.native_session import NativeSession, launch, open_app, pose, warm_frozen_camera


def build(app, path, setup):
    import carb
    from model.cell import Cell
    from model.judge import Judge
    from model.process import Process
    from model.scene import HAND

    class Workcell(Cell):
        def __init__(self):
            super().__init__(path, setup["configuration"])
            by_path = {value: name for name, value in setup["joints"].items()}
            self.names = [by_path[path] for path in self.dofs]
            self.home = self.target.copy()
            self.process = Process(self, self.config, self.prewire_report(setup["prewired_connections"]))
            if not self.process.prewire_ok:
                raise RuntimeError("A prewired circuit endpoint is outside mechanical seating")
            self.process.update(self.poses())
            self.checks = Judge(self, self.process)
            self.checks.update(self.poses())
            self.readout_attempt = None

            import omni.kit.app
            manager = omni.kit.app.get_app().get_extension_manager()
            manager.set_extension_enabled_immediate("isaacsim.robot_motion.motion_generation", True)
            from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

            kin = path.parent.parent / "kinematics"
            self.solver = LulaKinematicsSolver(str(kin / "robot_descriptor.yaml"),
                                               str(kin / "lula_franka_gen.urdf"))
            if list(self.solver.get_joint_names()) != setup["arms"]["right"]["joints"]:
                raise ValueError("The Lula and PhysX Panda joint orders differ")
            self.solver.set_robot_base_pose(self.base[:3].astype(float), self.base[[6, 3, 4, 5]].astype(float))
            self.solver.sampling_seed = self.config["seed"]
            self.solver.max_num_descents = 6

        def read(self):
            return tuple(getter()[0].copy() for getter in (
                self.robot.get_dof_positions, self.robot.get_dof_velocities,
                self.robot.get_dof_projected_joint_forces))

        def read_hands(self):
            actual = self.pose(HAND)
            return {"right": {"position_m": actual[:3].tolist(),
                              "quaternion_wxyz": actual[[6, 3, 4, 5]].tolist()}}, {
                "right": float(self.robot.get_dof_positions()[0, self.fingers].sum())}

        def advance(self, q, dq, tick):
            self.step(q, dq)
            poses = self.poses()
            self.process.update(poses)
            before = set(self.checks.events)
            self.checks.update(poses)
            for step in self.checks.events.keys() - before:
                print(f"Bridge step {step} passed at {self.seconds:.3f} s", flush=True)

        def update_usd(self):
            self.publish()

        def refresh_visuals(self):
            pass

    for name, value in setup["render"].items():
        carb.settings.get_settings().set(name, value)
    return Workcell()


class BridgeSession(NativeSession):
    def __init__(self, app, workcell, config, setup, *, frame_checked=False):
        # create_session already verified RGB in a separate process.
        super().__init__(app, workcell, config, setup, frame_checked=True)
        # The source commands feed forward velocities beyond PhysX's actual speed limits.
        self.velocity_limits.update(setup["feed_forward_limits_rad_s"])

    def kinematics(self, request):
        cell = self.workcell
        solver = cell.solver
        if request["op"] == "fk":
            position, rotation = solver.compute_forward_kinematics("panda_hand", np.asarray(request["q"], dtype=float))
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rotation, np.asarray(position).ravel()
            return {"pose": pose(transform)}
        target = request["pose"]
        seed = request.get("seed")
        if seed is None:
            seed = cell.robot.get_dof_positions()[0, cell.arm]
        q, valid = solver.compute_inverse_kinematics(
            "panda_hand", np.asarray(target["position_m"], dtype=float),
            np.asarray(target["quaternion_wxyz"], dtype=float), warm_start=np.asarray(seed, dtype=float),
            position_tolerance=.0002, orientation_tolerance=.002)
        return {"ok": True, "q": q.tolist()} if valid else {"ok": False}

    def capture(self, camera, depth="none"):
        from model.decade_readout import read_decades

        frame = super().capture(camera, depth)
        cell = self.workcell
        judge = cell.checks
        if (camera != "right_arm" or not cell.process.valid or judge.passed("record")
                or cell.process.fine_duration < judge.options["trim_hold_s"]):
            return frame
        origin = np.asarray(cell.config["table_origin_m"]) + cell.config["layout"]["Adjust"]
        try:
            with Image.open(io.BytesIO(base64.b64decode(frame["data_b64"]))) as image:
                digits, evidence = read_decades(np.asarray(image), frame, origin)
        except RuntimeError as error:
            cell.readout_attempt = {"time_s": cell.seconds, "issue": str(error)}
            return frame
        comparison = sum(int(multiple) * digit for multiple, digit in digits.items())
        upper, lower = cell.config["circuit"]["ratio_ohms"]
        judge.submit_visual_reading({
            "method": "arm_rgb", "camera": camera, "physics_step": self.ticks,
            "observation_size_px": frame["image_size"], "decade_digits": digits, "index_detection": evidence,
            "comparison_ohm": comparison, "measured_ohm": comparison * upper / lower,
        })
        cell.readout_attempt = judge.visual_reading
        if not judge.passed("record"):
            judge.visual_reading = None
        return frame

    def evaluate(self):
        verdict = self.workcell.checks.verdict()
        record = verdict["scoring_checks"]["record"]
        if not record["passed"]:
            record["evidence"]["observation"] = self.workcell.readout_attempt
        return {**verdict, "scoring_policy": "independent_progress", "video": self._finish_video()}


def create_session(seed):
    file = Path(__file__).resolve()
    # Keep renderer initialization out of the contact-sensitive PhysX process.
    subprocess.run([sys.executable, "-B", "-u", str(file)], check=True, timeout=600)
    return launch(file.parent, seed, build, native_physx=True,
                  session_type=BridgeSession, create_new_stage=False)


def check_first_frame():
    scene = Path(__file__).resolve().parent / "scene"
    setup = json.loads((scene / "initial_scene.json").read_text())
    app = open_app(native_physx=True, create_new_stage=False, render_settings=recording_settings(setup))
    try:
        warm_frozen_camera(app, scene / "initial_scene.usdc", setup)
    finally:
        app.close()


if __name__ == "__main__":
    check_first_frame()
