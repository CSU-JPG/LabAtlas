# LabAtlas Setup & Evaluation Guide

> **English** · [简体中文](setup_zh.md)

Complete reference for installing LabAtlas from scratch, running Oracle verification, evaluating agents, and integrating custom agents. Everything stays inside the cloned `LabAtlas/` directory.

## Requirements

| Component | Requirement |
| --- | --- |
| **OS & Python** | Linux x86-64 (desktop, workstation, or server), Bash, CPython 3.12 |
| **GPU** | NVIDIA RTX GPU with RT cores (see [Isaac Sim 6.2 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)) |
| **Containers** | Docker Engine with `docker compose` v2, Buildx, CPU/memory cgroups, and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) with CDI enabled |
| **Software** | Pinned [Harbor 0.23.0](https://pypi.org/project/harbor/0.23.0/); [NVIDIA Isaac Sim 6.2.0](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) container image; Python packages in [`../docker/isaac/requirements.txt`](../docker/isaac/requirements.txt) |
| **Assets** | `scenes/` and `solutions/` downloaded from Hugging Face into `./data/` (git-ignored) |

> Note: Each task's `environment/docker-compose.yaml` and `task.toml` set default container caps (`16 CPUs / 32 GB RAM / 2 GB shm` for `sim`, `8 CPUs / 4 GB RAM` for `main`) to keep benchmark runs consistent across machines. You can adjust those limits locally if you are not submitting official leaderboard runs.

All working files and outputs remain under `./.runtime/harbor/` and `./output/harbor/` inside `LabAtlas/`.

## 1. System prerequisites

These steps apply to any Linux x86-64 machine (local PC, workstation, or remote server) with an NVIDIA RTX GPU. Install the [NVIDIA driver](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html), [Docker Engine](https://docs.docker.com/engine/install/ubuntu/), and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) with [CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) configured:

```bash
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv ca-certificates curl tar gzip tzdata util-linux

nvidia-smi
nvidia-ctk cdi list
docker compose version
docker buildx version
./docker/preflight.sh resources
```

## 2. Download assets into `./data`

```bash
python3 -m pip install -U huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CSU-JPG/LabAtlas', repo_type='dataset', local_dir='data', allow_patterns=['scenes/**', 'solutions/**'])"
```

This downloads only the scenes and expert trajectories required for evaluation (~1.6 GB); omit `allow_patterns` to also download standalone `labs/`, `instruments/`, and published `runs/` (~4.9 GB).

Resulting directory layout inside `LabAtlas/`:

```text
LabAtlas/
├── docker/             # offline container build and preflight scripts
├── docs/               # setup guide and README media
├── scripts/            # asset staging helper (prepare_assets.py)
├── simbench/
│   ├── client.py       # public RobotClient SDK
│   ├── config/         # task atlas metadata and config schemas
│   ├── harbor/         # official Harbor CLI, agent adapters, and sandbox
│   ├── runtime/        # simulator core, RPC server, cameras, timing, verdict export
│   ├── scripts/        # container entrypoints (final_serve.sh, final_collect.sh)
│   └── workcell/       # Isaac Sim articulation and workcell session adapters
├── tasks/              # 45 standardized Harbor task packages
├── tests/              # GPU-free unit and release-integrity tests
└── data/               # downloaded assets (git-ignored)
    ├── scenes/         # 45 frozen USD/JSON initial scenes
    └── solutions/      # 45 expert replay archives (actions.npz)
```

## 3. Install pinned Harbor 0.23.0

`labatlas` expects Harbor 0.23.0 at `.tools/harbor-0.23.0/venv`:

```bash
python3.12 -m venv .tools/harbor-0.23.0/venv
source .tools/harbor-0.23.0/venv/bin/activate
python -m pip install 'harbor==0.23.0'
python -m pip install --no-deps -e .
labatlas --version
```

## 4. Fetch dependencies and build Docker images

Run `./docker/fetch_deps.sh` once on a networked Linux x86-64 workstation with access to PyPI, npm, Docker Hub, and NVIDIA NGC. Review the [Isaac Sim container terms](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) before downloading.

```bash
./docker/fetch_deps.sh
./docker/build.sh
./docker/preflight.sh run-egress
```

You do **not** need to install Isaac Sim directly on the host machine—everything runs inside Docker. `./docker/fetch_deps.sh` pulls `nvcr.io/nvidia/isaac-sim:6.2.0` and `python:3.12.16-slim-bookworm`, downloads the Linux wheels listed in [`../docker/isaac/requirements.txt`](../docker/isaac/requirements.txt) into `.tools/isaac-wheels/`, stages [Codex 0.171.0](https://github.com/openai/codex/releases/tag/rust-v0.171.0), and builds Harbor's egress-control helper. `./docker/build.sh` then produces `labatlas-isaac:6.2.0` and `labatlas-agent:codex-0.171.0` strictly offline from those local inputs.

### Isaac Sim container notes

- **NGC authentication (if required):** If pulling `nvcr.io/nvidia/isaac-sim:6.2.0` fails with an authentication or rate-limit error, log in to NVIDIA NGC with username `$oauthtoken` and your NGC API key before running `./docker/fetch_deps.sh`:

  ```bash
  docker login nvcr.io
  docker pull --platform linux/amd64 nvcr.io/nvidia/isaac-sim:6.2.0
  ```

- **Offline / air-gapped transfer:** Export the base or built image on a networked machine, copy the tarball over, and load it locally:

  ```bash
  # On a networked machine
  docker save nvcr.io/nvidia/isaac-sim:6.2.0 -o isaac-sim-6.2.0.tar

  # On the target machine
  docker load -i isaac-sim-6.2.0.tar
  ./docker/preflight.sh build
  ```

  (You can transfer the built `labatlas-isaac:6.2.0` image the same way to skip rebuilding.)

- **Rebuild one image or verify tags:** Use `./docker/build.sh isaac` or `./docker/build.sh agent` to rebuild a single image, and check built tags with:

  ```bash
  docker image ls 'labatlas-*'
  ```

## 5. Stage frozen scenes and expert trajectories

```bash
python scripts/prepare_assets.py data --check
python scripts/prepare_assets.py data
```

- Copies each scene to `tasks/<task>/environment/sim/scene/` and each expert trajectory to `tasks/<task>/solution/actions.npz`.
- Refuses to overwrite existing files whose contents differ.
- Use `--task 003` for a single task, or `--scenes-only` / `--solutions-only` to stage one subset.
- `./data` is the default path if omitted; you may also pass a custom directory.

## 6. Verify with Oracle (no API key required)

In each new shell, activate the Harbor environment, pick a GPU from `nvidia-ctk cdi list`, and confirm the Isaac Sim EULA after reading its terms:

```bash
source .tools/harbor-0.23.0/venv/bin/activate
export LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'
export LABATLAS_ACCEPT_ISAAC_EULA=Y

labatlas check -t all -a oracle
labatlas run -t 003 -a oracle
```

When `Official Harbor verifier reward: 1.0` prints, your GPU, scene, simulator image, and verifier are ready.

## Evaluating Agents

### Codex (official Harbor adapter)

`labatlas` runs Codex through official Harbor (`simbench.harbor.agent:LabAtlasCodex`) with `/workspace` sandboxing, host-allowlisted networking, and rendering-excluded wall-clock accounting. Credentials must reside in a regular file owned by your user with mode `0600`:

```bash
mkdir -p "$HOME/.labatlas" && chmod 700 "$HOME/.labatlas"

# API key mode
printf '{"OPENAI_API_KEY": "sk-your-key-here"}\n' > "$HOME/.labatlas/auth.json"
chmod 600 "$HOME/.labatlas/auth.json"
export LABATLAS_AUTH=api-key
export LABATLAS_MODEL_GATEWAY=https://api.openai.com/v1
export LABATLAS_AUTH_JSON="$HOME/.labatlas/auth.json"

# Or official ChatGPT subscription mode (after running `./.tools/codex login`)
# chmod 600 "$HOME/.codex/auth.json"
# export LABATLAS_AUTH=subscription
# export LABATLAS_MODEL_GATEWAY=https://chatgpt.com/backend-api/codex
# export LABATLAS_AUTH_JSON="$HOME/.codex/auth.json"

labatlas run -t 003 -m openai/<model-id> -r high
labatlas run -t all -m openai/<model-id> -r high
```

### Other official Harbor agents

For any other Harbor-supported agent (such as Claude Code or Gemini CLI), `labatlas` forwards directly to the official Harbor CLI. Configure standard provider credentials according to Harbor's documentation:

```bash
labatlas run -p tasks/003_lever_balance -e docker -a <harbor-agent> -m <model>
```

## Custom Agents

Inside the isolated agent container, agents talk to the simulator exclusively through [`../simbench/client.py`](../simbench/client.py) (`RobotClient`):

```python
from simbench.client import RobotClient

robot = RobotClient()
spec = robot.spec()                      # task description, joint limits, cameras
obs = robot.observe(depth="last")        # multi-view RGB PNG, optional z-depth, sensors
view = robot.inspect_camera(             # free-camera snapshot (does not move robot)
    azimuth_deg=45.0, elevation_deg=30.0, distance_m=1.2
)
pose = robot.fk("left", q=[0.0] * 7)     # forward kinematics
ik_sol = robot.ik("left", pose)          # inverse kinematics
robot.submit([{"type": "wait", "seconds": 0.5}])
status = robot.status()                  # remaining budget and steps (no score leaked)
```

Implement Harbor's standard `BaseAgent` interface and invoke the simulator through `RobotClient`.

## Results

| Run type | Output path |
| --- | --- |
| Reference Oracle | `./output/harbor/<task>/expert/<timestamp>/published/` |
| Single standard task | `./output/harbor/<task>/standard/<agent>_<model>-<effort>/<timestamp>/published/` |
| Full 45-task suite | `./output/harbor/suite/standard/<agent>_<model>-<effort>/<timestamp>/published/summary.json` |

Open `scoring_evidence.json` in each `published/` directory to inspect the reward and individual pass/fail criteria (plus recordings and trajectories when enabled).

## Unit Tests

Step 3 installs `labatlas` with `--no-deps` to keep the host Harbor environment minimal. Install the project dependencies first before running the GPU-free framework and release-integrity tests on Python 3.12:

```bash
python -m pip install -e .
python -B -m unittest discover -s tests -p "test_*.py" -v
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Model credentials must be in a file ... mode 0600 or stricter` | Run `chmod 600 "$LABATLAS_AUTH_JSON"` and ensure the file is owned by your user. |
| `Docker cannot enforce the task CPU limit` | Enable cgroup v2 CPU delegation or use a Docker daemon supporting CPU and memory cgroups. |
| GPU / CDI device not found | Run `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, check `nvidia-ctk cdi list`, and export `LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'`. |
| `Explicit prior Isaac Sim license agreement required` | Review the [Isaac Sim container terms](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) and export `LABATLAS_ACCEPT_ISAAC_EULA=Y`. |
| `Existing scene differs` or `Existing expert trajectory differs` | Remove the stale staged folder/file under `tasks/<task>/` and re-run `python scripts/prepare_assets.py data`. |
| Isaac Sim container cannot read `.tools/isaac-shader-cache` | If you reuse an existing shader cache directory with mode `0700`, grant read/traverse permissions to container UID `1234` (e.g., `chmod -R a+rX .tools/isaac-shader-cache`). |
