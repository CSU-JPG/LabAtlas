#!/bin/bash
set -euo pipefail
[[ "${ACCEPT_EULA:-}" == Y ]] || { echo 'Explicit prior Isaac Sim license agreement required' >&2; exit 1; }
export OMNI_KIT_ACCEPT_EULA=YES
trial=/tmp/labatlas-trial
umask 077
mkdir "$trial"
mkdir "$trial"/{home,cache,config,data,state,runtime,tmp,raw,export}
mkdir -p "$trial/kit-portable/cache"
cp -R /opt/labatlas-shader-cache "$trial/kit-portable/cache/nv_shadercache"
chmod -R u+rwX "$trial/kit-portable/cache/nv_shadercache"
export HOME="$trial/home" XDG_CACHE_HOME="$trial/cache" XDG_CONFIG_HOME="$trial/config"
export XDG_DATA_HOME="$trial/data" XDG_STATE_HOME="$trial/state" XDG_RUNTIME_DIR="$trial/runtime"
export TMPDIR="$trial/tmp" CUDA_CACHE_PATH="$trial/cache/cuda"
export LABATLAS_KIT_PORTABLE_TEMPLATE="$trial/kit-portable"
manifest="$LABATLAS_TASK_DIR/environment/sim/benchmark.json"
mapfile -t budget < <(/isaac-sim/python.sh -B -c 'import json,sys; d=json.load(open(sys.argv[1])); b=d["budget"]; print(d["seed"], b["wall_seconds"], b["max_steps"], b["max_images"], b["resets"], b.get("max_free_images", 0), sep="\n")' "$manifest")
[[ "${#budget[@]}" -eq 6 ]]
exec /isaac-sim/python.sh -B -m simbench serve \
  --task-dir "$LABATLAS_TASK_DIR" --results-dir "$trial/raw" \
  --ready-file "$trial/ready.json" --pid-file "$trial/server.pid" --listen 0.0.0.0 --port 8080 \
  --seed "${budget[0]}" --wall-seconds "${budget[1]}" --max-steps "${budget[2]}" --max-images "${budget[3]}" --resets "${budget[4]}" --max-free-images "${budget[5]}" \
  --startup-timeout 2300 --call-timeout 180 >"$trial/export/simulator.log" 2>&1
