"""Entry point for the packaged starch and iodine workcell."""

from pathlib import Path

from simbench.workcell.native_session import launch


def build(app, path, setup):
    from model.workcell import Workcell

    return Workcell(app, path, setup)


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build, warm_before_physics=True)

