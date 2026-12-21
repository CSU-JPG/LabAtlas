#!/bin/bash
set -euo pipefail
usd=(/isaac-sim/extscache/omni.usd.libs-*)
[[ ${#usd[@]} == 1 && -d "${usd[0]}/pxr" ]]
export PYTHONPATH="${usd[0]}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="${usd[0]}/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /isaac-sim/python.sh -B -u "$(dirname -- "$0")/adaptive.py"
