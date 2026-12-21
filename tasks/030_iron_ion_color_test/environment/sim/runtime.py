"""Start the Kinova workcell with the source task's PhysX and render lifecycle."""

import json
import os
from pathlib import Path

from model.signed_jaws import SignedJawSession
from simbench.runtime.camera_wire import SIZE
from simbench.config.task_config import load_task_config


class KinovaSession(SignedJawSession):
    # Like the source recorder, capture without writing rigid transforms back to USD.
    sync_camera_usd = False

    def refresh_visuals(self):
        self.workcell.refresh_visuals()


def create_session(seed):
    from isaacsim import SimulationApp

    sim = Path(__file__).resolve().parent
    config = load_task_config(sim.parents[1])
    if seed != config.seed:
        raise ValueError("This workcell uses one frozen initial state")
    scene = sim / "scene"
    setup = json.loads((scene / "initial_scene.json").read_text())
    gpu = int(os.environ.get("LABATLAS_GPU", "0"))
    args = [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/app/settings/persistent=false",
        "--/renderer/asyncInit=0",
    ]
    if portable := os.environ.get("LABATLAS_KIT_PORTABLE_ROOT"):
        args.extend(("--portable-root", portable))
    app = SimulationApp({
        "headless": True,
        "active_gpu": gpu,
        "physics_gpu": gpu,
        "multi_gpu": False,
        "renderer": "RealTimePathTracing",
        "max_bounces": setup["render_appearance"]["max_bounces"],
        "max_specular_transmission_bounces": setup["render_appearance"]["max_bounces"],
        "create_new_stage": False,
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
        "width": SIZE[0],
        "height": SIZE[1],
        "limit_cpu_threads": 4,
        "extra_args": args,
    })
    try:
        from workcell import Workcell

        # As in the source task, initialize the real stage before its first capture.
        workcell = Workcell(app, scene / "initial_scene.usdc", setup)
        return KinovaSession(app, workcell, config, setup)
    except Exception:
        app.close()
        raise
