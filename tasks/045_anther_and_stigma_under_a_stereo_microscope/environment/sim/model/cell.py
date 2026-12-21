"""Harbor adapter for the source tensor workcell and independent optical verifier."""
import carb
import numpy as np

from .microscope_monitor import MicroscopeMonitor
from .validate import Validator
from .workcell import HANDS, Workcell


class MicroscopeWorkcell(Workcell):
    def __init__(self, path, setup):
        cfg = setup["configuration"]
        super().__init__(path, cfg)
        by_path = {value: key for key, value in setup["joints"].items()}
        self.names = [by_path[str(p)] for p in self.dofs]
        self.home = self.target.copy()
        self.issued_effort = np.zeros(2, dtype=np.float32)
        cap = float(np.float32(max(cfg["execution"][k] for k in ("grip_force_N", "focus_grip_force_N"))))
        self.gripper_effort_limits_n = dict.fromkeys(("left", "right"), [-cap, cap])
        self.checks = Validator({
            "physics_hz": setup["physics_hz"], "configuration": cfg, "field_m": self.field,
            "focus_point_head_m": self.focus, "specimen_centers_pan_m": self.specimen,
        })
        self.checks.feed(0, self.initial)
        for k, v in setup["render"].items():
            carb.settings.get_settings().set(k, v)
        opts = cfg["scope"]
        self.monitor = MicroscopeMonitor(self.stage, tuple(opts["monitor_resolution_per_eye"]),
                                         opts.get("lcd_channel", "stereo"))
        self.last_image_step = -1

    def read(self):
        if not hasattr(self, "names"):
            return super().read()
        return tuple(fn()[0].copy() for fn in (self.robot.get_dof_positions, self.robot.get_dof_velocities,
                                              self.robot.get_dof_projected_joint_forces))

    def read_hands(self):
        poses, openings = {}, {}
        q = self.robot.get_dof_positions()[0]
        for i, side in enumerate(("left", "right")):
            p = self.pose(HANDS[i])
            poses[side] = {"position_m": p[:3].tolist(), "quaternion_wxyz": p[[6,3,4,5]].tolist()}
            openings[side] = float(q[self.finger[i]].sum())
        return poses, openings

    def set_gripper_effort(self, side, value):
        self.issued_effort[("left", "right").index(side)] = value

    def advance(self, q, dq, tick):
        self.step(q, dq, self.issued_effort)
        self.checks.feed(tick, super().read())

    def close(self):
        self.monitor.close()
        super().close()
