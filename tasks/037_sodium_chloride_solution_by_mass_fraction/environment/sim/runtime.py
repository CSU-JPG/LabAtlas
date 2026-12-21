"""Start the standalone two-arm saline workcell."""
from pathlib import Path

from simbench.workcell.native_session import launch
from model.signed_jaws import SignedJawSession


def build(app, path, setup):
    from workcell import Workcell

    return Workcell(app, path, setup)


def create_session(seed):
    return launch(Path(__file__).resolve().parent, seed, build,
                  warm_before_physics=True, session_type=SignedJawSession)
