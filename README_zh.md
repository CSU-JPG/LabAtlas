<h1 align="center"><a href="https://csu-jpg.github.io/LabAtlas.github.io/"><img src="docs/assets/logo.svg" alt="" height="44" align="top"></a>&nbsp;LabAtlas</h1>

<p align="center">
  <a href="https://csu-jpg.github.io/LabAtlas.github.io/"><img src="https://img.shields.io/badge/Website-LabAtlas-1e3a5f?logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://csu-jpg.github.io/LabAtlas.github.io/#/leaderboard"><img src="https://img.shields.io/badge/Leaderboard-live-0f766e" alt="Leaderboard"></a>
  <a href="https://arxiv.org/abs/2612.35038"><img src="https://img.shields.io/badge/arXiv-2612.35038-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/CSU-JPG/LabAtlas"><img src="https://img.shields.io/badge/Hugging%20Face-dataset-ffbd45?logo=huggingface&logoColor=1f2937" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb" alt="License: Apache-2.0"></a>
</p>

<p align="center"><b>具身智能离自主科学实验还有多远？</b></p>

<p align="center"><b>LabAtlas</b> 在 <b>45 个可复现仿真实验</b>、<b>8 个科学学科</b>与 <b>10 种机器人平台</b>上评测自主科学实验能力，并基于 <b>353 项物理执行与观测标准</b>进行独立验证。<br>
<a href="https://csu-jpg.github.io/LabAtlas.github.io/#/leaderboard"><b>Leaderboard</b></a> · <a href="https://csu-jpg.github.io/LabAtlas.github.io/#/runs">Agent Runs</a> · <a href="docs/setup_zh.md">完整安装指南</a> · <a href="README.md">English</a></p>

<p align="center">
  <img src="docs/assets/cases/lever_balance.gif" alt="杠杆平衡" title="003 · 杠杆平衡" width="32%">
  <img src="docs/assets/cases/hydraulic_piston.gif" alt="液压活塞位移" title="012 · 液压活塞位移" width="32%">
  <img src="docs/assets/cases/projection_spectroscope.gif" alt="投射分光镜" title="017 · 投射分光镜滤光片透射" width="32%">
</p>
<p align="center">
  <img src="docs/assets/cases/helmholtz_coils.gif" alt="亥姆霍兹线圈" title="018 · 亥姆霍兹线圈与磁针偏转" width="32%">
  <img src="docs/assets/cases/wheatstone_bridge.gif" alt="惠斯通电桥" title="021 · 惠斯通电桥测未知电阻" width="32%">
  <img src="docs/assets/cases/ammonia_fountain.gif" alt="氨气喷泉" title="026 · 氨气喷泉" width="32%">
</p>
<p align="center">
  <img src="docs/assets/cases/flame_colors.gif" alt="焰色反应" title="029 · 钠与钾的焰色反应" width="32%">
  <img src="docs/assets/cases/acid_base_titration.gif" alt="酸碱滴定" title="027 · 酸碱滴定" width="32%">
  <img src="docs/assets/cases/bell_jar_lung.gif" alt="钟罩肺通气" title="040 · 钟罩肺通气" width="32%">
</p>

<p align="center"><b>专家轨迹：</b> <b>杠杆平衡</b> · <b>液压活塞位移</b> · <b>投射分光镜</b> · <b>亥姆霍兹线圈</b> · <b>惠斯通电桥</b> · <b>氨气喷泉</b> · <b>焰色反应</b> · <b>酸碱滴定</b> · <b>钟罩肺通气</b><br><a href="https://csu-jpg.github.io/LabAtlas.github.io/#video"><b>▶ 观看介绍视频</b></a></p>

## 最新动态

- 🔥 **2026-12-21**：LabAtlas 正式发布！

## 项目概览

每个任务都在相互隔离的 Harbor 容器中运行：智能体阅读实验规程，通过 `RobotClient` 在 NVIDIA Isaac Sim 6.2 中操控实验器材并采集实时观测，最后由独立的私有验证器同时评测物理执行与科学有效性。

<p align="center"><img src="docs/assets/teaser.jpg" alt="LabAtlas 总览：45 个实验、8 个学科与 10 种机器人平台" width="100%"></p>

## 快速开始

**环境要求：** 配备 NVIDIA RTX GPU 的 Linux x86-64 机器（台式机、工作站或服务器），安装 Docker（Compose v2、`buildx`、CPU 与内存 cgroups）、启用 CDI 的 NVIDIA Container Toolkit 以及 Python 3.12。详细安装命令见 [`docs/setup_zh.md`](docs/setup_zh.md#system-prerequisites)。以下所有文件均保存在 `LabAtlas/` 目录内。

### 1. 克隆仓库并下载资产

冻结场景（`scenes/`）与专家回放轨迹（`solutions/`）单独托管于 Hugging Face，下载至 `./data/`（已被 git 忽略）：

```bash
git clone https://github.com/CSU-JPG/LabAtlas.git
cd LabAtlas
python3 -m pip install -U huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CSU-JPG/LabAtlas', repo_type='dataset', local_dir='data', allow_patterns=['scenes/**', 'solutions/**'])"
```

上述命令仅下载评测所需的场景与专家轨迹（约 1.6 GB）；如需同时下载独立的 `labs/`、`instruments/` 与已发布 `runs/`（共约 4.9 GB），去掉 `allow_patterns` 参数即可。

### 2. 安装 Harbor 并构建 Docker 镜像

在 `.tools/harbor-0.23.0/venv` 创建固定版本 Harbor 的 Python 3.12 虚拟环境，随后拉取基础镜像/依赖并离线构建仿真与智能体容器：

```bash
python3.12 -m venv .tools/harbor-0.23.0/venv
source .tools/harbor-0.23.0/venv/bin/activate
python -m pip install 'harbor==0.23.0'
python -m pip install --no-deps -e .
labatlas --version

# 拉取基础镜像、Python wheel、Codex 0.171.0 及 Harbor 出口控制辅助镜像（仅需一次）
./docker/fetch_deps.sh
# 严格基于本地输入离线构建 labatlas-agent 与 labatlas-isaac
./docker/build.sh
# 检查 Docker cgroups、本地镜像、SDK 完整性与 Harbor 辅助组件
./docker/preflight.sh run-egress
```

无需在宿主机安装 Isaac Sim：`./docker/fetch_deps.sh` 会拉取 `nvcr.io/nvidia/isaac-sim:6.2.0`，再由 `./docker/build.sh` 离线构建 `labatlas-isaac:6.2.0`（NGC 登录或离线 `docker load` 说明见 [`docs/setup_zh.md`](docs/setup_zh.md#isaac-sim-container-notes)）。下载前请先查阅 [NVIDIA Isaac Sim 容器许可条款](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim)。

### 3. 将资产部署至 `tasks/`

将下载的场景与专家轨迹复制到各任务目录（安全幂等，若文件内容不一致会拒绝覆盖）：

```bash
python scripts/prepare_assets.py data --check
python scripts/prepare_assets.py data
```

若只需部署单个任务或子集，可追加 `--task 003`、`--scenes-only` 或 `--solutions-only`。

### 4. 使用 Oracle 回放验证环境（无需 API Key）

查看可用的 CDI GPU 设备名并确认接受 Isaac Sim EULA，然后运行快速检查与 `003`（`lever_balance`）回放：

```bash
nvidia-ctk cdi list
export LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'
export LABATLAS_ACCEPT_ISAAC_EULA=Y

# 快速 CLI / 任务检查（不启动容器或 GPU）
labatlas check -t all -a oracle

# 在 Docker + Isaac Sim 中回放专家轨迹
labatlas run -t 003 -a oracle
```

当终端打印 `Official Harbor verifier reward: 1.0` 时，说明 GPU、容器、场景与验证器均已正常工作。

### 5. 评测智能体

- **Codex（API Key 模式）：** 凭证必须保存在当前用户拥有、权限为 `0600` 的普通文件中：

  ```bash
  mkdir -p "$HOME/.labatlas" && chmod 700 "$HOME/.labatlas"
  printf '{"OPENAI_API_KEY": "sk-your-key-here"}\n' > "$HOME/.labatlas/auth.json"
  chmod 600 "$HOME/.labatlas/auth.json"

  export LABATLAS_AUTH=api-key
  export LABATLAS_MODEL_GATEWAY=https://api.openai.com/v1
  export LABATLAS_AUTH_JSON="$HOME/.labatlas/auth.json"

  labatlas run -t 003 -m openai/<model-id> -r high
  # 将 `-t 003` 替换为 `-t all` 即可评测全部 45 个实验。
  ```

- **Codex（ChatGPT 订阅模式）：**

  ```bash
  ./.tools/codex login
  chmod 600 "$HOME/.codex/auth.json"

  export LABATLAS_AUTH=subscription
  export LABATLAS_MODEL_GATEWAY=https://chatgpt.com/backend-api/codex
  export LABATLAS_AUTH_JSON="$HOME/.codex/auth.json"

  labatlas run -t 003 -m openai/<model-id> -r high
  ```

- **其他官方 Harbor 智能体：** `labatlas` 对上游 `harbor` 做了轻量封装（支持短任务号、输入冻结、剔除渲染耗时与结果发布），原生 Harbor 参数可直接透传（会自动设置 `LABATLAS_HARBOR_ROOT`）：

  ```bash
  labatlas run -p tasks/003_lever_balance -e docker -a <agent> -m <model>
  ```

### 6. 查看评测结果

- **单个任务：** `./output/harbor/<task>/.../published/scoring_evidence.json`（包含逐项检查点通过结果与总分）。
- **全部 45 个任务：** `./output/harbor/suite/.../published/summary.json`。

更多关于系统准备、本地容器资源上限调整、自定义 `RobotClient` 智能体接入、无需 GPU 的单元测试及常见问题排查，请查阅 [`docs/setup_zh.md`](docs/setup_zh.md)。

## 开源协议

本仓库代码及 LabAtlas 原创的场景、器材、实验室环境与轨迹资产均采用 [Apache-2.0](LICENSE) 协议开源。场景中集成的第三方机器人模型（许可文件见 `scenes/*/licenses/`）及第三方基础容器镜像（如 NVIDIA Isaac Sim）遵循各自原有的许可协议。

## 引用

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
