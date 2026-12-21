"""Entry point for the packaged starch and iodine workcell."""

import base64
import os
from pathlib import Path

import numpy as np

from simbench.workcell.native_session import checked_rgb, launch


def build(app, path, setup):
    from model.workcell import Workcell

    return Workcell(app, path, setup)


def create_session(seed):
    session = launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True)
    if os.environ.get("LABATLAS_PREWARM_RGBD") == "1":
        try:
            def capture_observer():
                frame = session.capture("observer", depth="last")
                depth = np.frombuffer(base64.b64decode(frame["depth"]["data_b64"]), dtype="<f4")
                if not depth.any():
                    raise RuntimeError("Observer depth frame contains no scene detail")
                return frame

            checked_rgb("starch_iodine observer RGB-D", capture_observer)
        except Exception:
            session.close()
            raise
    return session

