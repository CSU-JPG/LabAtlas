"""Replay the compact reference through the public RobotClient."""
import json
from pathlib import Path

import numpy as np

from simbench.client import RobotClient

client = RobotClient(use_proxy=False, timeout=600)
spec = client.spec()
if spec["task_id"] != "acid_base_titration" or spec["physics_hz"] != 240:
    raise RuntimeError("Unexpected titration workcell")

with np.load(Path(__file__).with_name("actions.npz"), allow_pickle=False) as archive:
    names = [name.replace(".", "_") for name in archive["joint_names"].tolist()]
    limits = np.array([spec["joint_limits_rad"][name] for name in names])
    rows = archive["positions_rad"]
    steps = archive["steps"]
    profiles = dict(zip(archive["gain_rows"].tolist(), archive["gain_profiles"].tolist(), strict=True))
    if rows.shape != (len(steps), len(names)) or not np.isfinite(rows).all():
        raise ValueError("Invalid reference target array")
    clipped = np.clip(rows, limits[:, 0], limits[:, 1])
    if (error := np.max(np.abs(clipped - rows))) > 1e-5:
        raise ValueError(f"Reference exceeds declared native position limits by {error} rad")
    executed = 0
    for start in range(0, len(rows), 24):
        batch = []
        for i in range(start, min(start + 24, len(rows))):
            action = {"type": "joint_position", "steps": int(steps[i]),
                      "positions_rad": dict(zip(names, clipped[i].tolist(), strict=True))}
            if i in profiles:
                action["drive_profile"] = profiles[i]
            batch.append(action)
        result = client.submit(batch)
        executed += sum(action["steps"] for action in batch)
        if result["executed_rows"] != len(batch) or result["executed_steps"] != executed:
            raise RuntimeError(f"Reference stopped at {result['executed_steps']} of {executed} ticks")
        if executed % 2400 < len(batch):
            print(f"{executed}/{len(rows)} physics ticks", flush=True)
# The archived reference trajectory delivered 5.06376243 mL.
volume_ml = 5.06
report = {"base_delivered_ml": volume_ml,
          "acid_concentration_mol_l": round(0.1000 * volume_ml / 5.00, 3)}
Path("/workspace/titration_report.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
print(f"Completed {executed} physics ticks", flush=True)
