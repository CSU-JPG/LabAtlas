<h1 align="center"><a href="https://csu-jpg.github.io/LabAtlas.github.io/"><img src="docs/assets/logo.svg" alt="" height="44" align="top"></a>&nbsp;LabAtlas</h1>

<p align="center">
  <a href="https://csu-jpg.github.io/LabAtlas.github.io/"><img src="https://img.shields.io/badge/Website-LabAtlas-1e3a5f?logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://csu-jpg.github.io/LabAtlas.github.io/#/leaderboard"><img src="https://img.shields.io/badge/Leaderboard-live-0f766e" alt="Leaderboard"></a>
  <a href="https://arxiv.org/abs/2612.35038"><img src="https://img.shields.io/badge/arXiv-2612.35038-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/CSU-JPG/LabAtlas"><img src="https://img.shields.io/badge/Hugging%20Face-dataset-ffbd45?logo=huggingface&logoColor=1f2937" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb" alt="License: Apache-2.0"></a>
</p>

<p align="center"><b>How close is embodied AI to autonomous scientific experimentation?</b></p>

<p align="center"><b>LabAtlas</b> benchmarks autonomous experimentation across <b>45 reproducible simulated experiments</b>, <b>8 scientific disciplines</b>, and <b>10 robotic platforms</b>, verified on <b>353 physical execution and observation criteria</b>.<br>
<a href="https://csu-jpg.github.io/LabAtlas.github.io/#/leaderboard"><b>Leaderboard</b></a> · <a href="https://csu-jpg.github.io/LabAtlas.github.io/#/runs">Agent Runs</a> · <a href="docs/setup.md">Full Setup Guide</a> · <a href="README_zh.md">中文</a></p>

<p align="center">
  <img src="docs/assets/cases/lever_balance.gif" alt="Lever balance" title="003 · Lever balance" width="32%">
  <img src="docs/assets/cases/hydraulic_piston.gif" alt="Hydraulic piston displacement" title="012 · Hydraulic piston displacement" width="32%">
  <img src="docs/assets/cases/projection_spectroscope.gif" alt="Projection spectroscope" title="017 · Filter transmission with a projection spectroscope" width="32%">
</p>
<p align="center">
  <img src="docs/assets/cases/helmholtz_coils.gif" alt="Helmholtz coils" title="018 · Helmholtz coils and compass deflection" width="32%">
  <img src="docs/assets/cases/wheatstone_bridge.gif" alt="Wheatstone bridge" title="021 · Unknown resistance with a Wheatstone bridge" width="32%">
  <img src="docs/assets/cases/ammonia_fountain.gif" alt="Ammonia fountain" title="026 · Ammonia fountain" width="32%">
</p>
<p align="center">
  <img src="docs/assets/cases/flame_colors.gif" alt="Sodium and potassium flame colors" title="029 · Sodium and potassium flame colors" width="32%">
  <img src="docs/assets/cases/acid_base_titration.gif" alt="Acid-base titration" title="027 · Acid-base titration" width="32%">
  <img src="docs/assets/cases/bell_jar_lung.gif" alt="Bell jar lung ventilation" title="040 · Bell jar lung ventilation" width="32%">
</p>

<p align="center"><b>Expert trajectories:</b> <b>Lever balance</b> · <b>Hydraulic piston</b> · <b>Projection spectroscope</b> · <b>Helmholtz coils</b> · <b>Wheatstone bridge</b> · <b>Ammonia fountain</b> · <b>Flame colors</b> · <b>Acid-base titration</b> · <b>Bell jar lung ventilation</b><br><a href="https://csu-jpg.github.io/LabAtlas.github.io/#video"><b>▶ Watch the intro video</b></a></p>

## News

- 🔥 **2026-12-21**: LabAtlas is released!

## Overview

Each task runs inside isolated Harbor containers: an agent reads the protocol, controls laboratory apparatus in NVIDIA Isaac Sim 6.2 through `RobotClient`, collects live observations, and is scored by a private verifier on both physical execution and scientific validity.

<p align="center"><img src="docs/assets/teaser.jpg" alt="LabAtlas overview across 45 experiments, 8 disciplines, and 10 robotic platforms" width="100%"></p>

## Quick start

**Prerequisites:** A Linux x86-64 machine (desktop, workstation, or server) with an NVIDIA RTX GPU, Docker (Compose v2, `buildx`, CPU and memory cgroups), NVIDIA Container Toolkit with CDI, and Python 3.12. See [`docs/setup.md`](docs/setup.md#1-system-prerequisites) for installation commands. Everything below stays inside `LabAtlas/`.

### 1. Clone the repository and download assets

Frozen scenes (`scenes/`) and expert replay trajectories (`solutions/`) are hosted separately on Hugging Face and downloaded into `./data/` (git-ignored):

```bash
git clone https://github.com/CSU-JPG/LabAtlas.git
cd LabAtlas
python3 -m pip install -U huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CSU-JPG/LabAtlas', repo_type='dataset', local_dir='data', allow_patterns=['scenes/**', 'solutions/**'])"
```

This downloads only the scenes and expert trajectories required for evaluation (~1.6 GB); omit `allow_patterns` to also download standalone `labs/`, `instruments/`, and published `runs/` (~4.9 GB).

### 2. Install Harbor and build Docker images

Create a Python 3.12 virtual environment at `.tools/harbor-0.23.0/venv` with the pinned Harbor release, then fetch base images/dependencies and build the offline simulator and agent containers:

```bash
python3.12 -m venv .tools/harbor-0.23.0/venv
source .tools/harbor-0.23.0/venv/bin/activate
python -m pip install 'harbor==0.23.0'
python -m pip install --no-deps -e .
labatlas --version

# Fetch base images, Python wheels, Codex 0.171.0, and Harbor egress helper (one-time)
./docker/fetch_deps.sh
# Build labatlas-agent and labatlas-isaac strictly offline from local inputs
./docker/build.sh
# Confirm Docker cgroups, local images, SDK integrity, and Harbor helpers are ready
./docker/preflight.sh run-egress
```

No host-side Isaac Sim install is required: `./docker/fetch_deps.sh` pulls `nvcr.io/nvidia/isaac-sim:6.2.0` and `./docker/build.sh` builds `labatlas-isaac:6.2.0` offline (see [`docs/setup.md`](docs/setup.md#isaac-sim-container-notes) for NGC login or offline `docker load` steps). Review the [NVIDIA Isaac Sim container terms](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) before downloading the base image.

### 3. Stage assets into `tasks/`

Copy the downloaded scenes and expert trajectories into each task directory (safe and idempotent; refuses to overwrite modified files):

```bash
python scripts/prepare_assets.py data --check
python scripts/prepare_assets.py data
```

To stage a single task or subset, append `--task 003`, `--scenes-only`, or `--solutions-only`.

### 4. Verify your setup with an Oracle replay (no API key required)

Check your available CDI GPU identifier and confirm acceptance of the Isaac Sim EULA, then run a CLI check and replay task `003` (`lever_balance`):

```bash
nvidia-ctk cdi list
export LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'
export LABATLAS_ACCEPT_ISAAC_EULA=Y

# Fast CLI/task check (does not start containers or GPU)
labatlas check -t all -a oracle

# Replay the expert trajectory inside Docker + Isaac Sim
labatlas run -t 003 -a oracle
```

When `Official Harbor verifier reward: 1.0` prints, your GPU, containers, scene, and verifier are working end-to-end.

### 5. Evaluate an agent

- **Codex (API key mode):** credentials must live in a regular file owned by your user with mode `0600`:

  ```bash
  mkdir -p "$HOME/.labatlas" && chmod 700 "$HOME/.labatlas"
  printf '{"OPENAI_API_KEY": "sk-your-key-here"}\n' > "$HOME/.labatlas/auth.json"
  chmod 600 "$HOME/.labatlas/auth.json"

  export LABATLAS_AUTH=api-key
  export LABATLAS_MODEL_GATEWAY=https://api.openai.com/v1
  export LABATLAS_AUTH_JSON="$HOME/.labatlas/auth.json"

  labatlas run -t 003 -m openai/<model-id> -r high
  # Replace `-t 003` with `-t all` to evaluate all 45 experiments.
  ```

- **Codex (ChatGPT subscription mode):**

  ```bash
  ./.tools/codex login
  chmod 600 "$HOME/.codex/auth.json"

  export LABATLAS_AUTH=subscription
  export LABATLAS_MODEL_GATEWAY=https://chatgpt.com/backend-api/codex
  export LABATLAS_AUTH_JSON="$HOME/.codex/auth.json"

  labatlas run -t 003 -m openai/<model-id> -r high
  ```

- **Other official Harbor agents:** `labatlas` wraps upstream `harbor` for short task IDs, input freezing, render-excluded timing, and result publishing. Native Harbor flags are forwarded directly (`LABATLAS_HARBOR_ROOT` is set automatically):

  ```bash
  labatlas run -p tasks/003_lever_balance -e docker -a <agent> -m <model>
  ```

### 6. Inspect results

- **Single task:** `./output/harbor/<task>/.../published/scoring_evidence.json` (per-criterion pass/fail results and overall reward).
- **Full 45-task suite:** `./output/harbor/suite/.../published/summary.json`.

See [`docs/setup.md`](docs/setup.md) for system prerequisites, adjusting local container resource limits, custom `RobotClient` agent integration, GPU-free unit tests, and troubleshooting.

## License

[Apache-2.0](LICENSE) for the code and LabAtlas-authored scenes, instruments, laboratory environments, and trajectories. Bundled third-party robot models (see `scenes/*/licenses/`) and third-party base container images (such as NVIDIA Isaac Sim) remain under their respective licenses.

## Citation

```bibtex
@misc{fu2026measuringprogressembodiedai,
  title         = {Measuring progress in embodied {AI} for autonomous scientific experimentation},
  author        = {Yuming Fu and Yiming Luo and Lirong Zeng and Feifei Chen and Jiahao Tang and Yixuan Ye and Linjie Li and Yang Bai and Haochen Han and Wenci Xin and Xuehao Tian and Weijia Wu and Alex Jinpeng Wang},
  year          = {2026},
  eprint        = {2612.35038},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.35038}
}
```
