"""Offline permission probe for the Harbor Codex image."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ..client import RobotClient
from .subscription import PROFILE, command, config_flags


WORKSPACE = Path("/workspace")
CODEX_BINARY = Path("/opt/labatlas/.tools/codex")
CODEX_HOME = Path("/home/benchmark/.codex")
CODEX_SECRETS = Path("/home/benchmark/.codex-secrets")
INFERENCE_TIMING = Path("/run/labatlas-inference")


def guard_flags(*, extra_denied=()):
    files = {":minimal": "read", str(CODEX_BINARY): "read",
             "/opt/labatlas/simbench": "read", str(WORKSPACE): "write",
             str(CODEX_HOME): "deny", str(CODEX_SECRETS): "deny", str(INFERENCE_TIMING): "deny", "/proc": "deny"}
    files.update(dict.fromkeys(extra_denied, "deny"))
    entries = ",".join(json.dumps(key) + "=" + json.dumps(value) for key, value in files.items())
    return config_flags((
        "default_permissions=" + json.dumps(PROFILE),
        f"permissions.{PROFILE}={{filesystem={{{entries}}},network={{enabled=true}}}}",
    ))


PROBE = """
import os
from pathlib import Path
import sys

sys.path.insert(0, "/opt/labatlas")
from simbench.client import RobotClient

work, address, *private = sys.argv[1:]
marker = Path(work) / "marker"
if marker.read_text() != "public":
    raise SystemExit(11)
marker.write_text("isolated")
for path in (*private, "/proc/self/environ"):
    try:
        Path(path).read_bytes()
    except OSError:
        pass
    else:
        raise SystemExit(12)
if any(name in os.environ for name in ("CODEX_API_KEY", "OPENAI_API_KEY", "CODEX_ACCESS_TOKEN")):
    raise SystemExit(13)
if not isinstance(RobotClient(address, timeout=5, use_proxy=False).spec(), dict):
    raise SystemExit(14)
"""


def probe():
    if os.getuid() == 0:
        raise ValueError("The Harbor Codex image must run the agent as a non-root user.")
    address = os.environ.get("LABATLAS_API_URL", "http://127.0.0.1:8080")
    if address != "http://127.0.0.1:8080":
        raise ValueError("Missing the fixed private LabAtlas simulator endpoint.")
    with ExitStack() as resources:
        for root in (CODEX_HOME, CODEX_SECRETS):
            root.mkdir(mode=0o700, exist_ok=True)
        work = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix=".probe-", dir=WORKSPACE)))
        public = work / "marker"
        public.write_text("public", encoding="utf-8")
        secret = CODEX_SECRETS / "auth.json"
        alias = CODEX_HOME / "auth.json"
        with secret.open("x", encoding="utf-8") as stream:
            resources.callback(secret.unlink)
            secret.chmod(0o600)
            stream.write('{"OPENAI_API_KEY":"synthetic-probe"}')
        alias.symlink_to(secret)
        resources.callback(alias.unlink)
        env = {"PATH": os.defpath, "HOME": os.environ["HOME"], "CODEX_HOME": str(CODEX_HOME)}
        argv = [str(CODEX_BINARY), "sandbox", "-P", PROFILE, "-C", str(WORKSPACE), *guard_flags(),
                "--", sys.executable, "-I", "-B", "-c", PROBE,
                str(work), address, str(secret), str(alias)]
        status = command(argv, env, WORKSPACE, 20, visible=True)
        if status or public.read_text(encoding="utf-8") != "isolated":
            raise ValueError(f"Codex tool sandbox did not pass its permission check (exit {status}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    try:
        probe()
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"LabAtlas Codex capability probe failed: {exc}\n")


if __name__ == "__main__":
    main()
