"""Launch the frozen mobile robot and expose the original drive modes."""
from pathlib import Path

from simbench.runtime import cameras
from simbench.workcell.native_session import NativeSession, launch

BASE_CHANNELS = {
    "base_x_m": "Base odometry x in world metres",
    "base_y_m": "Base odometry y in world metres",
    "base_yaw_rad": "Base odometry yaw about world up in radians",
}


class MobileSession(NativeSession):
    def __init__(self, app, workcell, config, setup, *, frame_checked=False):
        super().__init__(app, workcell, config, setup, frame_checked=frame_checked)
        self.joint_limits.update(workcell.limits)
        self.velocity_limits = workcell.wheel_limits
        self.camera_specs = cameras.camera_specs(self.stage,self.cameras,set(self.cameras))

    def spec(self):
        return {**super().spec(), "instruments": BASE_CHANNELS}

    def observe(self, camera=None, *, depth="none"):
        result = super().observe(camera,depth=depth)
        result["instrument"] = dict(zip(BASE_CHANNELS,self.workcell.odometry(),strict=True))
        return result

    def step_until(self, action, stopped):
        names = [name for name in action.get("positions_rad",{}) if name not in self.velocity_limits]
        indices = [self.indices[name] for name in names]
        for side in action.get("grippers_m",{}):
            indices.extend(self.fingers[side])
        wheel_speeds = action.get("velocity_rad_s",{})
        self.workcell.position_axes = indices
        self.workcell.wheel_rates = {self.indices[name]:speed for name,speed in wheel_speeds.items()}
        return super().step_until(action,stopped)


def build(app, path, setup):
    from workcell import Workcell

    return Workcell(app,path,setup)


def create_session(seed):
    return launch(Path(__file__).resolve().parent,seed,build,warm_before_physics=True,
                  session_type=MobileSession)
