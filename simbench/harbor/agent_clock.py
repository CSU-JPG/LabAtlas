"""Private simulator clock status shared with the local Harbor runner."""

import json
from math import isfinite
import os
from pathlib import Path
import re

HOST_CLOCK_DIR = "LABATLAS_HARBOR_CLOCK_DIR"
CLOCK_DIRECTORY = Path("/run/labatlas-agent-clock")
PUBLISH_INTERVAL_S = 2
MAX_STATUS_AGE_S = 60


def status_path(directory, clock_id):
    if not isinstance(clock_id, str) or re.fullmatch(r"[0-9a-f]{32}", clock_id) is None:
        raise ValueError("Invalid simulator clock identity")
    return Path(directory) / f"{clock_id}.json"


def write_status(path, remaining, timestamp):
    # The containing job directory is private to the launcher. The simulator
    # runs under a different UID, so let the launcher read the completed file.
    pending = path.with_suffix(".writing")
    try:
        with pending.open("w", encoding="utf-8") as stream:
            json.dump({"remaining_time_s": remaining, "monotonic_s": timestamp}, stream,
                      allow_nan=False)
        pending.chmod(0o644)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def read_status(path, now):
    status = json.loads(path.read_text(encoding="utf-8"))
    remaining, timestamp = status["remaining_time_s"], status["monotonic_s"]
    if (type(remaining) not in (int, float) or not isfinite(remaining) or remaining < 0
            or type(timestamp) not in (int, float) or not 0 <= now - timestamp < MAX_STATUS_AGE_S):
        raise ValueError("Simulator clock status is invalid or stale")
    return remaining, timestamp
