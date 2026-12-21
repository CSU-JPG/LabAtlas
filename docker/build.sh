#!/usr/bin/env bash
# Build only from locally loaded bases and narrowly staged project files.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
layout=$root/docker
agent_base=python:3.12.16-slim-bookworm
isaac_base=nvcr.io/nvidia/isaac-sim:6.2.0
agent_image=labatlas-agent:codex-0.171.0
isaac_image=labatlas-isaac:6.2.0
agent_sources=(
    __init__.py
    client.py
    runtime/__init__.py
    runtime/camera_wire.py
    harbor/__init__.py
    harbor/agents.py
    harbor/container_agent.py
    harbor/subscription.py
)
wheelhouse=$root/.tools/isaac-wheels
isaac_wheels=(numpy-2.3.1 scipy-1.17.0 pyyaml-6.0.3 pillow-12.3.0)
isaac_extra_wheels=(imageio_ffmpeg-0.6.0-py3-none-manylinux2014_x86_64.whl threadpoolctl-3.7.0-py3-none-any.whl)
agent_wheels=(
    numpy-2.3.1-cp312-cp312-manylinux_2_28_x86_64.whl
    scipy-1.17.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
    pillow-12.3.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
)
target=${1:-all}

case "$target" in
    all|agent|isaac) ;;
    *) printf 'Usage: %s [all|agent|isaac]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: %s [all|agent|isaac]\n' "$0" >&2
    exit 2
fi
command -v docker >/dev/null || { echo 'Docker CLI is not available.' >&2; exit 1; }
docker buildx version >/dev/null || { echo 'Docker Buildx is required; stage the project-local plugin before building.' >&2; exit 1; }
export DOCKER_BUILDKIT=1

require_base() {
    local arch
    arch=$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$1") || {
        printf 'Load the approved offline image before building: %s\n' "$1" >&2
        exit 1
    }
    if [[ $arch != linux/amd64 ]]; then
        printf 'Expected a locally loaded linux/amd64 image for %s, got %s.\n' "$1" "$arch" >&2
        exit 1
    fi
}
require_file() {
    if [[ ! -f $1 || -L $1 ]]; then
        printf 'Missing or non-regular build input: %s\n' "$1" >&2
        exit 1
    fi
}

if [[ $target == all || $target == agent ]]; then
    require_base "$agent_base"
    for wheel in "${agent_wheels[@]}"; do require_file "$wheelhouse/$wheel"; done
    for name in "${agent_sources[@]}"; do require_file "$root/simbench/$name"; done
    require_file "$root/.tools/codex"
    require_file "$root/.tools/codex-resources/bwrap"
    require_file "$root/.tools/codex-resources/codex-code-mode-host"
fi
if [[ $target == all || $target == isaac ]]; then
    require_base "$isaac_base"
    for stem in "${isaac_wheels[@]}"; do
        matching=("$wheelhouse"/"$stem"-cp312-cp312-*x86_64.whl)
        if (( ${#matching[@]} != 1 )); then
            printf 'Expected exactly one Linux wheel for %s in %s.\n' "$stem" "$wheelhouse" >&2
            exit 1
        fi
        require_file "${matching[0]}"
    done
    for wheel in "${isaac_extra_wheels[@]}"; do require_file "$wheelhouse/$wheel"; done
fi

runtime=$root/.runtime/harbor
(umask 077; mkdir -p -- "$runtime")
work=$(mktemp -d "$runtime/image-context.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
if [[ $target == all || $target == agent ]]; then
    mkdir -p "$work/agent/simbench" "$work/agent/wheels"
    for wheel in "${agent_wheels[@]}"; do install -m 0444 "$wheelhouse/$wheel" "$work/agent/wheels/"; done
    for name in "${agent_sources[@]}"; do
        mkdir -p "$(dirname "$work/agent/simbench/$name")"
        install -m 0444 "$root/simbench/$name" "$work/agent/simbench/$name"
    done
    install -m 0555 "$root/.tools/codex" "$work/agent/codex"
    install -m 0555 "$root/.tools/codex-resources/bwrap" "$work/agent/bwrap"
    install -m 0555 "$root/.tools/codex-resources/codex-code-mode-host" "$work/agent/codex-code-mode-host"
    docker build --platform linux/amd64 --network none --pull=false \
        -f "$layout/agent/Dockerfile" -t "$agent_image" "$work/agent"
fi
if [[ $target == all || $target == isaac ]]; then
    mkdir -p "$work/isaac/wheels"
    for stem in "${isaac_wheels[@]}"; do
        install -m 0444 "$wheelhouse"/"$stem"-cp312-cp312-*x86_64.whl "$work/isaac/wheels/"
    done
    for wheel in "${isaac_extra_wheels[@]}"; do
        install -m 0444 "$wheelhouse/$wheel" "$work/isaac/wheels/"
    done
    install -m 0444 "$layout/isaac/requirements.txt" "$work/isaac/wheels/requirements.txt"
    docker build --platform linux/amd64 --network none --pull=false \
        -f "$layout/isaac/Dockerfile" -t "$isaac_image" "$work/isaac"
fi
