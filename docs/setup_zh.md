# LabAtlas 安装与评测指南

> [English](setup.md) · **简体中文**

从零安装 LabAtlas、运行 Oracle 验证、评测智能体以及接入自定义智能体的完整参考。所有工作文件与输出均保存在克隆下来的 `LabAtlas/` 目录内。

## 环境要求

| 组件 | 要求 |
| --- | --- |
| **操作系统与 Python** | Linux x86-64（台式机、工作站或服务器），Bash，CPython 3.12 |
| **GPU** | 支持 RT Core 的 NVIDIA RTX GPU（参见 [Isaac Sim 6.2 环境要求](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)） |
| **容器环境** | Docker Engine（含 `docker compose` v2、Buildx、CPU/内存 cgroups）以及已启用 CDI 的 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| **软件依赖** | 固定版本 [Harbor 0.23.0](https://pypi.org/project/harbor/0.23.0/)；[NVIDIA Isaac Sim 6.2.0](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) 容器镜像；[`../docker/isaac/requirements.txt`](../docker/isaac/requirements.txt) 中的 Python 包 |
| **数据集资产** | 从 Hugging Face 下载到 `./data/`（已被 git 忽略）的 `scenes/` 与 `solutions/` |

> 说明：为保证不同机器间的评测一致性，每个任务的 `environment/docker-compose.yaml` 与 `task.toml` 默认设置了容器资源上限（`sim` 容器 `16 CPUs / 32 GB RAM / 2 GB shm`，`main` 容器 `8 CPUs / 4 GB RAM`）。若仅在本地调试、不提交官方榜单，可按需调整这些限制。

所有临时运行文件与评测输出均位于 `LabAtlas/` 下的 `./.runtime/harbor/` 与 `./output/harbor/`。

<a id="system-prerequisites"></a>
## 1. 系统准备

以下步骤适用于任意配备 NVIDIA RTX GPU 的 Linux x86-64 机器（本地 PC、工作站或远程服务器）。请先安装 [NVIDIA 驱动](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)、[Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 以及启用了 [CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) 的 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)：

```bash
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv ca-certificates curl tar gzip tzdata util-linux

nvidia-smi
nvidia-ctk cdi list
docker compose version
docker buildx version
./docker/preflight.sh resources
```

## 2. 下载资产到 `./data`

```bash
python3 -m pip install -U huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('CSU-JPG/LabAtlas', repo_type='dataset', local_dir='data', allow_patterns=['scenes/**', 'solutions/**'])"
```

上述命令仅下载评测所需的场景与专家轨迹（约 1.6 GB）；如需同时下载独立的 `labs/`、`instruments/` 与已发布 `runs/`（共约 4.9 GB），去掉 `allow_patterns` 参数即可。

下载完成后 `LabAtlas/` 的目录结构如下：

```text
LabAtlas/
├── docker/             # 离线容器构建与预检脚本
├── docs/               # 安装指南（中/英）与 README 媒体资源
├── scripts/            # 资产部署辅助脚本（prepare_assets.py）
├── simbench/
│   ├── client.py       # 对外公开的 RobotClient SDK
│   ├── config/         # 任务列表元数据与配置模式
│   ├── harbor/         # 官方 Harbor CLI、智能体适配器与沙箱
│   ├── runtime/        # 仿真核心、RPC 服务、相机、计时与结果导出
│   ├── scripts/        # 容器入口脚本（final_serve.sh、final_collect.sh）
│   └── workcell/       # Isaac Sim 关节控制与工作单元会话适配器
├── tasks/              # 45 个标准化 Harbor 任务包
├── tests/              # 无需 GPU 的单元测试与发布完整性检查
└── data/               # 下载的数据资产（已被 git 忽略）
    ├── scenes/         # 45 个冻结的 USD/JSON 初始场景
    └── solutions/      # 45 个专家回放档案（actions.npz）
```

## 3. 安装固定版本 Harbor 0.23.0

`labatlas` 默认使用 `.tools/harbor-0.23.0/venv` 下的 Harbor 0.23.0：

```bash
python3.12 -m venv .tools/harbor-0.23.0/venv
source .tools/harbor-0.23.0/venv/bin/activate
python -m pip install 'harbor==0.23.0'
python -m pip install --no-deps -e .
labatlas --version
```

## 4. 拉取依赖并构建 Docker 镜像

在可访问 PyPI、npm、Docker Hub 与 NVIDIA NGC 的联网 Linux x86-64 机器上执行一次 `./docker/fetch_deps.sh`。下载前请查阅 [Isaac Sim 容器许可条款](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim)。

```bash
./docker/fetch_deps.sh
./docker/build.sh
./docker/preflight.sh run-egress
```

**无需**在宿主机直接安装 Isaac Sim——全部仿真均在 Docker 内运行。`./docker/fetch_deps.sh` 会拉取 `nvcr.io/nvidia/isaac-sim:6.2.0` 与 `python:3.12.16-slim-bookworm`，将 [`../docker/isaac/requirements.txt`](../docker/isaac/requirements.txt) 所列 Linux wheel 下载到 `.tools/isaac-wheels/`，准备好 [Codex 0.171.0](https://github.com/openai/codex/releases/tag/rust-v0.171.0)，并构建 Harbor 的出口网络控制辅助镜像。随后 `./docker/build.sh` 会严格基于上述本地输入离线构建 `labatlas-isaac:6.2.0` 与 `labatlas-agent:codex-0.171.0`。

<a id="isaac-sim-container-notes"></a>
### Isaac Sim 容器说明

- **NGC 登录认证（如遇拉取失败）：** 若拉取 `nvcr.io/nvidia/isaac-sim:6.2.0` 时出现鉴权或限流错误，请先使用用户名 `$oauthtoken` 与你的 NGC API Key 登录，再执行 `./docker/fetch_deps.sh`：

  ```bash
  docker login nvcr.io
  docker pull --platform linux/amd64 nvcr.io/nvidia/isaac-sim:6.2.0
  ```

- **离线 / 隔离环境迁移：** 可在联网机器导出基础镜像或已构建镜像，拷贝到目标机器后导入：

  ```bash
  # 在联网机器上导出
  docker save nvcr.io/nvidia/isaac-sim:6.2.0 -o isaac-sim-6.2.0.tar

  # 在目标机器上导入
  docker load -i isaac-sim-6.2.0.tar
  ./docker/preflight.sh build
  ```

  （已构建好的 `labatlas-isaac:6.2.0` 也可按相同方式迁移，免去重复构建。）

- **单独重建镜像或检查标签：** 使用 `./docker/build.sh isaac` 或 `./docker/build.sh agent` 仅重建单个镜像，并查看当前镜像标签：

  ```bash
  docker image ls 'labatlas-*'
  ```

## 5. 部署冻结场景与专家轨迹

```bash
python scripts/prepare_assets.py data --check
python scripts/prepare_assets.py data
```

- 将每个场景复制到 `tasks/<task>/environment/sim/scene/`，并将对应专家轨迹复制到 `tasks/<task>/solution/actions.npz`。
- 幂等安全：若目标已存在且内容不一致，会拒绝覆盖。
- 可追加 `--task 003` 仅部署单个任务，或使用 `--scenes-only` / `--solutions-only` 仅部署某一子集。
- 若省略路径参数，默认从 `./data` 读取，也可传入自定义目录。

## 6. 使用 Oracle 验证环境（无需 API Key）

在每个新终端中激活 Harbor 虚拟环境，从 `nvidia-ctk cdi list` 选择一张 GPU，并在阅读许可条款后确认接受 Isaac Sim EULA：

```bash
source .tools/harbor-0.23.0/venv/bin/activate
export LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'
export LABATLAS_ACCEPT_ISAAC_EULA=Y

labatlas check -t all -a oracle
labatlas run -t 003 -a oracle
```

终端输出 `Official Harbor verifier reward: 1.0` 即表示 GPU、场景、仿真镜像和验证器均已就绪。

## 评测智能体

### Codex（官方 Harbor 适配器）

`labatlas` 通过官方 Harbor 适配器（`simbench.harbor.agent:LabAtlasCodex`）运行 Codex，内置 `/workspace` 沙箱、域名白名单网络策略以及剔除渲染耗时的墙钟计时。凭证必须保存在当前用户拥有、权限不宽松于 `0600` 的普通文件中：

```bash
mkdir -p "$HOME/.labatlas" && chmod 700 "$HOME/.labatlas"

# API Key 模式
printf '{"OPENAI_API_KEY": "sk-your-key-here"}\n' > "$HOME/.labatlas/auth.json"
chmod 600 "$HOME/.labatlas/auth.json"
export LABATLAS_AUTH=api-key
export LABATLAS_MODEL_GATEWAY=https://api.openai.com/v1
export LABATLAS_AUTH_JSON="$HOME/.labatlas/auth.json"

# 或官方 ChatGPT 订阅模式（先运行 `./.tools/codex login`）
# chmod 600 "$HOME/.codex/auth.json"
# export LABATLAS_AUTH=subscription
# export LABATLAS_MODEL_GATEWAY=https://chatgpt.com/backend-api/codex
# export LABATLAS_AUTH_JSON="$HOME/.codex/auth.json"

labatlas run -t 003 -m openai/<model-id> -r high
labatlas run -t all -m openai/<model-id> -r high
```

### 其他官方 Harbor 智能体

对于 Harbor 支持的其他智能体（如 Claude Code 或 Gemini CLI），`labatlas` 会直接透传至官方 Harbor CLI。请按 Harbor 官方文档配置对应模型提供商凭证：

```bash
labatlas run -p tasks/003_lever_balance -e docker -a <harbor-agent> -m <model>
```

## 接入自定义智能体

在隔离的智能体容器内，所有与仿真器的交互均通过 [`../simbench/client.py`](../simbench/client.py)（`RobotClient`）完成：

```python
from simbench.client import RobotClient

robot = RobotClient()
spec = robot.spec()                      # 任务说明、关节限位与相机信息
obs = robot.observe(depth="last")        # 多视角 RGB PNG、可选 z-depth 与传感器读数
view = robot.inspect_camera(             # 自由视角快照（不会移动机械臂）
    azimuth_deg=45.0, elevation_deg=30.0, distance_m=1.2
)
pose = robot.fk("left", q=[0.0] * 7)     # 正运动学
ik_sol = robot.ik("left", pose)          # 逆运动学
robot.submit([{"type": "wait", "seconds": 0.5}])
status = robot.status()                  # 剩余预算与步数（不泄露得分）
```

只需实现 Harbor 标准的 `BaseAgent` 接口并通过 `RobotClient` 调用仿真器即可接入自定义智能体。

## 评测结果

| 运行类型 | 输出路径 |
| --- | --- |
| 参考 Oracle | `./output/harbor/<task>/expert/<timestamp>/published/` |
| 单任务标准评测 | `./output/harbor/<task>/standard/<agent>_<model>-<effort>/<timestamp>/published/` |
| 全量 45 任务评测 | `./output/harbor/suite/standard/<agent>_<model>-<effort>/<timestamp>/published/summary.json` |

打开各 `published/` 目录中的 `scoring_evidence.json`，即可查看总奖励分、逐项检查点通过情况（以及启用时的录制视频与轨迹文件）。

## 单元测试

在 Python 3.12 下运行无需 GPU 的框架与发布完整性单元测试：

```bash
python -B -m unittest discover -s tests -p "test_*.py" -v
```

## 常见问题排查

| 报错现象 | 解决方法 |
| --- | --- |
| `Model credentials must be in a file ... mode 0600 or stricter` | 执行 `chmod 600 "$LABATLAS_AUTH_JSON"`，并确认文件归当前用户所有。 |
| `Docker cannot enforce the task CPU limit` | 启用 cgroup v2 CPU 委派，或使用支持 CPU 与内存 cgroups 的 Docker daemon。 |
| GPU / CDI 设备未找到 | 执行 `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`，用 `nvidia-ctk cdi list` 查看设备名，并导出 `LABATLAS_GPU_DEVICE='nvidia.com/gpu=0'`。 |
| `Explicit prior Isaac Sim license agreement required` | 阅读 [Isaac Sim 容器许可条款](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) 后导出 `LABATLAS_ACCEPT_ISAAC_EULA=Y`。 |
| `Existing scene differs` or `Existing expert trajectory differs` | 删除 `tasks/<task>/` 下过期的已部署目录或文件，然后重新执行 `python scripts/prepare_assets.py data`。 |
