"""Codex CLI configuration, and process cleanup."""
import os
from pathlib import Path
import shutil
import signal
import subprocess



# Keep the SDK as the only tool surface configured by the trial.
CODEX_TOOL_SETTINGS = (
    "apps._default.enabled=false",
    "features.apps=false",
    "features.plugins=false",
    "features.remote_plugin=false",
    "features.skill_mcp_dependency_install=false",
    "features.tool_suggest=false",
    "features.image_generation=false",
)


def select_codex_binary(requested=None, root=None):
    if requested:
        return shutil.which(requested)
    root = root if root is not None else Path(__file__).resolve().parents[2]
    bundled = root / ".tools" / "codex"
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which("codex")


def stop_agent(process):
    # A process group dedicated to this invocation prevents background tool
    # processes from running into trusted scoring. This is not an OS isolation claim.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)
