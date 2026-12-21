#!/usr/bin/env bash
# Run once on a connected Linux x86-64 workstation before the offline builds.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="$PWD/.tools/harbor-0.23.0/venv/bin/python"
if [[ $# != 0 || ! -x "$python" ]]; then
    echo "Install Harbor in .tools/harbor-0.23.0/venv first, then run ./docker/fetch_deps.sh without arguments." >&2
    exit 2
fi
"$python" -I -B - <<'PY'
import platform
import sys
from importlib.metadata import version

if (sys.platform, platform.machine(), sys.version_info[:2], version("harbor")) != ("linux", "x86_64", (3, 12), "0.23.0"):
    sys.exit("Use Linux x86-64, CPython 3.12 and Harbor 0.23.0.")
PY
./docker/preflight.sh resources
docker compose version
docker buildx version
mkdir -p .tools/{isaac-wheels,isaac-shader-cache,codex-resources,offline}
"$python" -m pip download --only-binary=:all: --no-deps \
    -r docker/isaac/requirements.txt --dest .tools/isaac-wheels

# All tasks share the same base image, including the reference runs.
work=$(mktemp -d "$PWD/.tools/codex-stage.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
vendor=package/vendor/x86_64-unknown-linux-musl
curl --fail --show-error --location --retry 3 --output "$work/codex.tgz" \
    https://registry.npmjs.org/@openai/codex/-/codex-0.171.0-linux-x64.tgz
tar -xzf "$work/codex.tgz" -C "$work" \
    "$vendor/bin/codex" "$vendor/bin/codex-code-mode-host" "$vendor/codex-resources/bwrap"
install -m 0755 "$work/$vendor/bin/codex" .tools/codex
install -m 0755 "$work/$vendor/bin/codex-code-mode-host" .tools/codex-resources/codex-code-mode-host
install -m 0755 "$work/$vendor/codex-resources/bwrap" .tools/codex-resources/bwrap

docker pull --platform linux/amd64 python:3.12.16-slim-bookworm
docker pull --platform linux/amd64 nvcr.io/nvidia/isaac-sim:6.2.0

# Ask the pinned Harbor installation to build and name its own network helper.
"$python" -I -B - <<'PY'
import asyncio
from pathlib import Path
import subprocess

from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.docker.utils import default_docker_platform, ensure_docker_image_built


async def prepare():
    platform = await default_docker_platform()
    subprocess.run(["docker", "pull", "--platform", platform,
                    DockerEnvironment._EGRESS_CONTROL_KERNEL_PROBE_IMAGE], check=True)
    image = await ensure_docker_image_built(
        docker_name=DockerEnvironment._EGRESS_CONTROL_SIDECAR_DOCKER_NAME,
        docker_build_context=DockerEnvironment._EGRESS_CONTROL_SIDECAR_CONTEXT_PATH,
        dockerfile_path=DockerEnvironment._egress_control_sidecar_dockerfile_path(),
        build_args={},
        platform=platform,
    )
    Path(".tools/offline/harbor-egress-image.ref").write_text(image + "\n", encoding="utf-8")


asyncio.run(prepare())
PY
./docker/preflight.sh build
