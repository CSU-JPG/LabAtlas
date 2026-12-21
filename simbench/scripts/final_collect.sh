#!/bin/bash
set -euo pipefail
trial=/tmp/labatlas-trial
IFS= read -r pid < "$trial/server.pid"
[[ "$pid" =~ ^[0-9]+$ ]] && [[ "$pid" -gt 0 ]]
kill -USR1 "$pid"
for _ in {1..190}; do
    if [[ -s "$trial/raw/result.json" ]]; then
        exec /isaac-sim/python.sh -B -m simbench.runtime.export_verdict "$trial/raw/result.json" "$trial/export" "${LABATLAS_TASK_DIR##*/}"
    fi
    kill -0 "$pid"
    sleep 1
done
echo 'Trusted verdict did not finalize in time' >&2
exit 1
