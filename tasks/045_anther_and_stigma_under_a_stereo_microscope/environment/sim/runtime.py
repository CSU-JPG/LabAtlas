"""Keep the native microscope optics synchronized with physical robot control."""
from pathlib import Path

import numpy as np

from simbench.workcell.native_session import NativeSession, launch


def build(app, path, setup):
    from model.cell import MicroscopeWorkcell

    return MicroscopeWorkcell(path, setup)


class MicroscopeSession(NativeSession):
    def refresh_visuals(self):
        from model.microscope_scene import HEAD, update_monitor_cable

        cell = self.workcell
        cell.publish_transforms()
        update_monitor_cable(cell.stage, cell.pose(HEAD))
        if cell.last_image_step == self.ticks:
            return
        state = cell.clock
        cell.monitor.capture(subframes=24 if cell.last_image_step < 0 else 2, render_step=self._render)
        if cell.clock != state:
            raise RuntimeError("Optical rendering advanced the microscope physics")
        cell.last_image_step = self.ticks


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True,
                  create_new_stage=False, session_type=MicroscopeSession)
