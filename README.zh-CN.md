# OpenDM

![DM1-Flash：迈向灵巧智能](docs/image/dm1-flash-header-zh.jpg)

<p align="center">
  <a href="https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%84-Tech_Report-b31b1b" alt="Tech Report"></a>
  <a href="https://www.dexmal.com/blog/dm1-flash"><img src="https://img.shields.io/badge/📖-Tech_Blog-blue" alt="Tech Blog"></a>
  <a href="https://huggingface.co/Dexmal/DM1-Flash"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/Dexmal/DM1-Flash"><img src="https://img.shields.io/badge/%F0%9F%A4%96-ModelScope-624AFF" alt="ModelScope"></a>
  <a href="https://maas.dexmal.com/"><img src="https://img.shields.io/badge/MaaS-Online-brightgreen.svg" alt="MaaS"></a>
  <a href="#许可"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | 简体中文
</p>

## DM1-Flash：迈向灵巧智能

**DM1-Flash** 是我们推出的 50 亿参数轻量级机器人基础模型，在单一策略中统一推理与灵巧操作。我们将示范动作与其背后的推理过程配对，让模型同时学习*做什么*和*怎么动*。DM1-Flash 能读懂场景中的文字，通过推理规划多步操作，精确执行动作，并根据视觉反馈纠正错误。统一的动作表示使模型能够在不同构型的机器人之间实现零样本迁移。同一模型支持两种模式：Thinking 模式下先进行显式推理再生成动作，Non-Thinking 模式下直接生成动作以降低延迟。

> [!NOTE]
> 如果你正在使用 **DM0.5**，可以前往 [DM0.5 使用文档](docs/zh/README.dm05.zh-CN.md) 查看模型权重、推理与 SFT 指南，或直接查看 [v0.1.0 版本快照](https://github.com/dexmal/opendm/tree/v0.1.0)。

## 🔥 最新动态

- [2026-12-28] **Dexmal × vLLM** — vLLM-Omni 现已**原生支持 DM1-Flash**，单卡即可运行 Thinking 和 Non-Thinking 两种模式。查看 [vLLM-Omni 部署指南](https://huggingface.co/Dexmal/DM1-Flash#deploy-with-vllm-omni)。
- [2026-12-28] 🚀 **DM1-Flash 正式发布！** 50 亿参数轻量化机器人基础模型，在单一策略中统一推理思考（Thinking）与跨机型灵巧操作。欢迎阅读 [DM1-Flash: Towards Dexterous Intelligence](https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf)，或查看[技术博客](https://www.dexmal.com/blog/dm1-flash)、[评测结果](#评测结果)与[快速开始](#快速开始)。
- [2026-10-12] 更新 [RoboTwin2.0 SFT 配置](playground/dm05_robotwin2.py)，新增多任务加权采样、原生 14 维 state/action 归一化补齐、task/subtask prompt 处理。
- [2026-10-06] 🤗 **DM0.5 已成为 Hugging Face LeRobot 官方支持的模型之一！** 此次集成将 DM0.5 带入 LeRobot 生态，方便更多机器人研究者和开发者使用。欢迎参考 [LeRobot 使用指南](https://huggingface.co/docs/lerobot/main/en/dm05) 开始体验。
- [2026-09-23] 已在 XPolicyLab 开源 [OpenDM policy](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/OpenDM)，提供 RoboDojo 数据转换、基于 DM05-MEM 的 memory SFT，以及已发布 DM05-MEM-Robodojo-Sim 模型的仿真评测流程。
- [2026-09-15] 🏆 **KDDI Research 基于 DM0.5 微调的 VLA-DM0.5 模型登顶** [RoboChallenge Table30 V2](https://robochallenge.cn/) 榜单。
- [2026-09-14] 🏆 **DM0.5 登顶** [RoboColiseum 四项能力榜单](https://robocoliseum.ai/leaderboard)，在指令遵循、空间推理、鲁棒性和通用操作四个维度均排名第一，是唯一包揽四榜第一的模型。

<details>
<summary>更早的 DM0.5 动态（2026-07 – 2026-08）</summary>

- [2026-08-26] 发布 [DM05-MEM-Robodojo-Sim](https://huggingface.co/Dexmal/DM05-MEM-Robodojo-Sim)，面向 RoboDojo-Sim 中 ARX X5 双臂操作任务的微调模型，配套评测接入见 [XPolicyLab PR #101](https://github.com/XPolicyLab/XPolicyLab/pull/101)。
- [2026-08-25] 🏆 **DM0.5 登顶** [RoboDojo-Sim](https://robodojo-benchmark.com/)，综合得分为 24.90，平均成功率为 19.34%，其中 Memory 维度领先优势最为显著。
- [2026-08-03] 已发布 AgileX COBOT Magic 与 DOS-W1 的[真机机型改动说明](docs/zh/robot_platforms.md)，记录相机改动及机型名称映射。
- [2026-07-24] DM0.5 已新增 SO101 pick cube 微调 checkpoint 和 LoRA SFT 流程。参考 [DM05 SO101 LoRA 训练指南](docs/zh/dm05_so101_lora_training.md)。
- [2026-07-17] DM0.5 已开源 RoboTwin2.0 generalist 模型 checkpoint，以及基于 DM0.5 预训练模型的监督微调（SFT）代码。参考 [DM05 RoboTwin2.0 训练与评测指南](docs/zh/dm05_robotwin2.md)。
- [2026-07-09] DM0.5 正式发布。更多模型细节请阅读[技术博客](https://www.dexmal.com/blog/dm0.5/index.html)。

</details>

## 评测结果

除非另有说明，以下所有 **DM1-Flash** 评测结果均使用同一个 50 亿参数模型在 **Thinking** 模式下测得。

### 公开机器人评测基准

#### RoboChallenge Zero

真机零样本操作基准（8 项任务，单臂与双臂各 4 项），对比 12 个模型的成功率与平均耗时。

| 模型 | 成功率 &uarr; | 平均耗时 (s) &darr; |
| :--- | ---: | ---: |
| GPT-6.3 Astra | 70.00% | 754.35 |
| Gemini 4 Neon | 62.50% | 1,373.66 |
| Claude Opus 5.6 | 55.00% | 1,085.68 |
| GPT-6.2 Astra | 55.00% | 370.95 |
| GPT-6 Astra | 50.00% | 673.59 |
| Claude Fable 5.2 | 50.00% | 1,000.05 |
| **DM1-Flash (5B)** | **35.00%** | **166.13** |
| Claude Opus 5.5 | 32.50% | 1,212.26 |
| Qwen4-Max | 22.50% | 2,088.20 |
| Kimi K3.1 Pro | 12.50% | 1,259.48 |
| GLM-5.4 | 7.50% | 2,997.44 |
| DeepSeek V4.1 Flash | 5.00% | 2,284.22 |

#### RoboDojo-Sim

仿真操作基准（42 项任务），同时对比零样本通用模型与针对该基准微调的机器人策略。破折号表示未报告该项结果。

| 模型 | 评测方式 | 综合得分 &uarr; | 成功率 &uarr; |
| :--- | :--- | ---: | ---: |
| Claude Fable 5.2 | 零样本 | 64.90 | &mdash; |
| **DM1-Flash (5B)** | **零样本** | **44.41** | **35.03%** |
| Claude Opus 5.5 | 零样本 | 39.40 | &mdash; |
| GPT-6 Astra | 零样本 | 28.97 | 22.48% |
| Claude Fable 5.1 | 零样本 | 27.60 | &mdash; |
| DeepSeek V4.1 Flash | 零样本 | 2.99 | 1.92% |
| GPT-5.5 | 零样本 | 1.13 | 0.88% |
| PhysBrain-1.5-VLA-3B | 基准微调 | 50.47 | 45.78% |
| GigaBrain-0.8-WAM-Preview | 基准微调 | 45.38 | 39.43% |
| WALL-WM-2.0-Preview | 基准微调 | 44.80 | 38.51% |
| Era0 | 基准微调 | 43.80 | 38.58% |
| WorldScape Policy 2.5-Preview | 基准微调 | 42.45 | 36.05% |
| Motubrain 2.0 | 基准微调 | 41.28 | 33.91% |
| DM0.5 | 基准微调 | 24.90 | 19.34% |
| &pi;<sub>0.5</sub> | 基准微调 | 11.41 | 6.91% |

#### LIBERO-PRO

零样本 DM1-Flash 与针对 LIBERO 微调的机器人策略对比（40 项任务 × 5 类扰动，共 10,000 回合）。

| 模型 | 评测方式 | 成功率 &uarr; |
| :--- | :--- | ---: |
| **DM1-Flash (5B)** | **零样本** | **75.14%** |
| RageVLA n1 | 基准微调 | 73.00% |
| GeoMerge-OPD | 基准微调 | 67.30% |
| AT-RoPE | 基准微调 | 59.40% |
| PreWAM | 基准微调 | 58.70% |
| SafeRobo CPT | 基准微调 | 57.11% |
| OpenWAM-&alpha; | 基准微调 | 55.71% |
| Faster-WAM | 基准微调 | 54.50% |
| &pi;<sub>0.5</sub> | 基准微调 | 53.20% |

#### RoboLab

零样本 DM1-Flash 与 RoboLab（120 项任务）官方 Leaderboard 各机器人策略的成功率对比。

| 模型 | 评测方式 | 成功率 &uarr; |
| :--- | :--- | ---: |
| **DM1-Flash (5B)** | **零样本** | **61.25%** |
| TG-WGI-RSI | Leaderboard | 61.00% |
| FLUX-mimic-x | Leaderboard | 54.60% |
| Lakeside | Leaderboard | 51.00% |
| Cosmos3-Nano-Policy | Leaderboard | 36.80% |
| &pi;<sub>0.5</sub> | Leaderboard | 28.00% |
| DreamZero | Leaderboard | 25.70% |
| &pi;<sub>0</sub>-FAST | Leaderboard | 15.50% |
| GR00T N1.6 | Leaderboard | 7.20% |

#### LocoManiLab（下游微调）

在仿真 Unitree G1 人形机器人移动操作基准 LocoManiLab 上，对比各模型经监督微调（SFT）后的成功率。

| 模型 | 策略泛化成功率 &uarr; | 域随机化成功率 &uarr; |
| :--- | ---: | ---: |
| [**DM1-Flash-LocoManiLab**](https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab) | **50.26%** | **80.57%** |
| XR-1 | 47.90% | 69.00% |
| DM0.5 | 42.70% | 70.20% |
| &pi;<sub>0.5</sub> | 36.50% | 60.50% |

### 视觉语言理解与空间推理

13 项公开视觉语言基准的零样本评测得分（0&ndash;100 分，越高越好）。计算总平均分时各项基准等权；13 项基准明细见[技术报告](https://www.dexmal.com/blog/dm1-flash)。

| 能力维度 | DM1-Flash<br>(5B) | PhysBrain 1.5<br>(8B) | Hy-E-VLM-1.0<br>(30B-A3B) | Claude Fable 5.2<br>(High) | GPT-6.3 Astra<br>(High) | Gemini 4 Neon<br>(High) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 指代与可供性（5 项） | **77.78** | 76.88 | 73.56 | 66.65 | 82.10 | 83.92 |
| 空间定位与放置（4 项） | **74.99** | 66.30 | 63.28 | 72.07 | 85.98 | 90.55 |
| 三维空间推理（1 项） | **85.05** | 86.20 | 70.00 | 84.19 | 94.48 | 95.90 |
| 通用视觉与具身问答（3 项） | **73.07** | 76.90 | 79.27 | 68.62 | 89.97 | 82.96 |
| **13 项均值** | **76.39** | 74.35 | 71.44 | 70.12 | 86.06 | 86.66 |

## 模型

| 模型 | 描述 | 权重地址 |
| --- | --- | --- |
| DM1-Flash | 50 亿参数的轻量级机器人基础模型，在单一策略中统一推理与跨机型灵巧操作 | [🤗 Hugging Face](https://huggingface.co/Dexmal/DM1-Flash) / [🤖 ModelScope](https://www.modelscope.cn/models/Dexmal/DM1-Flash) |
| DM1-Flash-LocoManiLab | 在 LocoManiLab 上经监督微调（SFT）的 DM1-Flash，用于 Unitree G1 人形机器人的移动操作 | [🤗 Hugging Face](https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab) / [🤖 ModelScope](https://www.modelscope.cn/models/Dexmal/DM1-Flash-LocoManiLab) |
| DM0.5 | 通用 VLA 基础模型（更多微调权重见 [DM0.5 使用文档](docs/zh/README.dm05.zh-CN.md)） | [🤗 Hugging Face](https://huggingface.co/collections/Dexmal/dm05) / [🤖 ModelScope](https://www.modelscope.cn/collections/Dexmal/DM05) |

## 快速开始

DM1-Flash 使用配套的开源推理框架 [**Dexinf**](https://github.com/dexmal/dexinf)。该框架基于 Rust 和 CUDA 实现，为多种机器人提供统一的 HTTP 接口。

### 环境要求

```text
系统要求：
Linux x86-64
NVIDIA GPU
NVIDIA Driver（兼容 CUDA 12.8）
Docker
NVIDIA Container Toolkit
约 20 GiB 额外宿主内存（用于首次启动权重校验）

支持 GPU：
NVIDIA GeForce RTX 4090、RTX PRO 6000 Blackwell 或 H100 80GB HBM3
```

`serve-checkpoint` 会自动识别可见 GPU。以下示例已在 RTX 4090 上验证。

### 1. 拉取运行时并下载模型权重

拉取 Dexinf 运行时镜像，并下载完整模型目录（包含权重、配置文件、tokenizer、chat template 与归一化统计文件）。[安装 Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
DEXINF_RUNTIME_IMAGE=dexmal/dexinf:runtime-0.1.1
docker pull "$DEXINF_RUNTIME_IMAGE"
hf download Dexmal/DM1-Flash --local-dir ./dm1-flash
DM1_FLASH_DIR="$(realpath ./dm1-flash)"
```

如果本机已有完整权重目录，直接将 `DM1_FLASH_DIR` 设为该目录的绝对路径即可。

### 2. 启动推理服务

请在同一个终端中运行以下命令：

```bash
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  "$DEXINF_RUNTIME_IMAGE" serve-checkpoint --model /models/dm1-flash --candidate

curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

上例使用第 `0` 张 GPU，将模型目录以只读方式挂载到容器中，并在本机 `http://127.0.0.1:8000` 提供服务。如需多卡张量并行以进一步降低推理延迟（`--dm1-tp` 支持 `1`、`2`、`4`、`8` 张同型号 GPU），以双卡为例，将 `--gpus 'device=0'` 改为 `--gpus '"device=0,1"'`，并将 `--candidate` 改为 `--candidate --dm1-tp 2` 即可。

### 3. 发送推理请求

默认使用 `POST /v1/infer`，在请求体里选择模式、机型和输出。下面两种写法使用权重目录 `examples/piperx/` 中的同一组合成观测。图像依次为头部、左腕、右腕。关节状态先左臂后右臂，每臂包含 6 个关节角（弧度）和夹爪开度（米）。

**用 curl 发送 Multipart 请求**

```bash
(
  cd "$DM1_FLASH_DIR/examples/piperx" &&
  curl -fsS http://127.0.0.1:8000/v1/infer \
    -F mode=no_cot -F robot_type=piperx -F output=tcp -F state_space=joint \
    -F 'text=pick up the blue block' -F 'states=<states.json' \
    -F image=@head.png -F image=@left.png -F image=@right.png
)
```

**用 Python 标准库发送 JSON 请求**

```bash
python3 - "$DM1_FLASH_DIR/examples/piperx" <<'PY'
import base64
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

sample = Path(sys.argv[1])
body = {
    "mode": "no_cot",
    "robot_type": "piperx",
    "output": "tcp",
    "state_space": "joint",
    "text": "pick up the blue block",
    "states": json.loads((sample / "states.json").read_text()),
    "images": [
        base64.b64encode((sample / name).read_bytes()).decode("ascii")
        for name in ("head.png", "left.png", "right.png")
    ],
}
request = Request("http://127.0.0.1:8000/v1/infer", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=60) as response:
    result = json.load(response)
print(json.dumps(result["actions"]))
PY
```

读取 JSON 响应中的 `actions` 获取 50 步动作。PiperX 的 TCP 输出每步 14 个数值，左右臂的绝对目标分别以各自的基座坐标系表示。将 `mode` 改为 `cot` 可同时返回 `thinking` 和 `answer`。

在 `POST /v1/infer` 中修改 `robot_type` 即可在内置的 9 种机型（`piperx`、`franka`、`so101`、`aloha`、`arx5`、`yam`、`dosw1`、`nexarm`、`so101_nexarm`）间直接切换。各机型的相机顺序、单位及标定要求见下方完整说明或查询 `GET /{robot}/metadata`（同时兼容原有 `/process_frame` 接口）。

<details>
<summary>查看完整 HTTP 请求、机型配置与响应参数说明</summary>

**请求体参数与默认值**

| 字段 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | `no_cot` | `no_cot` 直接生成动作，`cot` 启用 Thinking。 |
| `robot_type` | `piperx` | 见下方九种机型的相机顺序和状态维度。 |
| `output` | `tcp` | `tcp` 返回绝对 TCP 目标。`joint` 要求关节输入，服务端通过 IK 生成关节指令。`eef` 要求原生 EEF 输入。 |
| `state_space` | `joint` | 表示实测状态的坐标空间（`joint` 为实测关节、`tcp` 为规范接触位姿、`eef` 为原生末端位姿）。输出为 `eef` 时默认使用 `eef`；当关节与 TCP 输入维度相同时，建议显式传入。 |

启动容器时可在镜像名前用 `-e` 设置 `DEXINF_DM1_DEFAULT_MODE`、`DEXINF_DM1_DEFAULT_ROBOT_TYPE`、`DEXINF_DM1_DEFAULT_OUTPUT` 和 `DEXINF_DM1_DEFAULT_STATE_SPACE`。显式请求字段优先。

JSON 用数值数组传 `states`，用按相机顺序排列的 Base64 PNG 或 JPEG 字符串数组传 `images`。也可使用 OpenDM 的 `observation` 对象，传入 `prompt`、`state`、`robot_type`、`control_mode` 和 `images`，其中 `images` 为从 `"1"` 开始连续编号的对象。可选 `sampling.seed`，`sampling.num_steps` 固定为 10。DM1 不使用 `speed` 字段。

**Multipart 请求字段**

| 字段 | 类型 | 约束与用途 |
| --- | --- | --- |
| `text` | 字符串，必填 | 任务指令，去除首尾空白后长度 1–4096 字符。 |
| `states` | JSON 数组文本，必填 | 与图像同步的实测状态，须提供对应维度的有限数值。使用 curl 时可通过 `-F 'states=<states.json'` 发送文件内容。 |
| `image` | 文件，必填、可重复 | 按下方相机顺序为每个视角发送一张同步 RGB PNG 或 JPEG，单图最大 8 MiB。 |
| `tcp_frame` | 字符串，可选 | 传入规范 TCP 反馈时，接受的坐标系名称为 `canonical_contact_in_each_arm_base`。 |
| `image_keys` | JSON 字符串数组文本，可选 | 按 `image` 字段的上传顺序列出相机名称，如 `["head","left_wrist","right_wrist"]`。请使用下表中的顺序。对于 `nexarm`，显式提供相机名称后可使用其他上传顺序。 |
| `joint_units`、`calibration`、`calibration_sha256` | 文本字段，条件必填 | 参见下方 SO101 与 SO101–NexArm 关节输入要求。 |
| `include_joint_commands` | 布尔文本，默认 `false` | 在显式传入 `state_space=joint` 的 TCP 请求中设为 `true`，可同时运行 IK 并返回关节指令。 |
| `session_id` | 字符串，可选 | 观测历史的会话 ID，去除首尾空白后最长为 256 个字符。同一回合内的请求应复用相同的会话 ID、推理模式和机型。 |
| `current_action_step` | 非负整数文本 | `session_id` 非空时必填，按 30 Hz 计数。无会话时默认为 `0`。 |
| `memory_enabled`、`reset_memory` | 布尔文本，默认分别为 `true` 和 `false` | `memory_enabled=false` 跳过历史观测。`reset_memory=true` 清空当前会话的历史记录。 |
| `include_ik_diagnostics` | 布尔文本，默认 `false` | 返回 TCP 锚点、相对动作以及 IK 运行时的诊断信息。 |
| `include_history_diagnostics` | 布尔文本，默认 `false` | 返回所选历史帧的帧龄与像素 SHA-256 哈希。 |

布尔字段使用 `true` 或 `false`。两个短路径的请求体上限为 96 MiB。当前观测最多包含 32 个字段，每个文本字段最大 512 KiB。单图最多 3,686,400 像素，所有视角解码为 RGB 后总计不超过 32 MiB。运行时采用 10 步扩散与 `tcp_state_mode=no_state`，并利用实测状态将模型相对动作转换为绝对目标。

**相机顺序与状态维度**

| `robot_type` | 相机顺序 | `joint` 维度 | `tcp` / `eef` 维度 |
| --- | --- | ---: | ---: |
| `dosw1`、`aloha`、`yam`、`arx5`、`piperx` | `head`、`left_wrist`、`right_wrist` | 14 | 14 |
| `so101_nexarm` | `head`、`left_wrist`、`right_wrist` | 12 | 14 |
| `nexarm` | `left`、`right`、`top`、`wrist` | 6 | 7 |
| `franka` | `camera1`、`camera2`、`wrist` | 8 | 7 |
| `so101` | `top`、`wrist` | 6 | 7 |

通过 `GET /{robot}/metadata` 可查询相机名称、输出形状、末端坐标系，以及各臂关节与夹爪的单位和限位。双臂状态先列左臂，再列右臂。PiperX 每臂的关节输入依次为 6 个关节角（弧度）和夹爪开度（米）。

输入 `tcp` 或 `eef` 状态时，每臂按 `[x, y, z, rx, ry, rz, gripper]` 传入数据。位姿以该臂的基座坐标系表示，位置单位为米，姿态用旋转向量表示，单位为弧度。每臂的 `tcp_gripper_unit` 和 `tcp_gripper_max` 分别指定夹爪开度的单位和上限。ARX5 在 `state_space=eef` 时使用各臂的 `eef_link`。

- 对于 `so101`，`joint_units` 支持 `lerobot_degrees`（默认）、`urdf_radians` 或 `lerobot_normalized`。使用 `lerobot_normalized` 时，需传入以 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll` 和 `gripper` 为键的 `calibration` JSON 对象。每项包含整数 `range_min`、`range_max` 和 `drive_mode`，其中 `0 <= range_min < range_max <= 4095`，`drive_mode` 取 `0` 或 `1`。
- 对于 `so101_nexarm`，需传入 `joint_units={"left":"lerobot_degrees","right":"urdf_radians"}`，并将 `GET /so101_nexarm/metadata` 返回的 `calibration_sha256` JSON 对象填入同名表单字段。

如需使用观测历史，请在回合开始时调用 `start_episode`，通过 `push_history_frame` 上传观测，并在最后一次推理后调用 `end_episode`。同一回合内保持模式、机型和 `session_id` 一致。例如，用 `/no_cot/piperx/tcp/start_episode` 开始回合，然后在 `/v1/infer` 请求体中传入对应字段。上传历史帧时使用 `logical_action_step`，推理时使用 `current_action_step`，两者均按 30 Hz 计数。运行时从已上传的帧中选取最多 16 个历史时刻的观测，相邻时刻间隔 1 秒。

**两个短路径的 HTTP 200 JSON 响应字段**

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `mode`、`robot`、`output`、`enable_cot` | 字符串、布尔值 | 推理模式、机型配置、输出空间及是否启用 Thinking。 |
| `metadata.latency_ms` | 数值 | 推理请求耗时（毫秒），包含排队时间。 |
| `input_tokens`、`output_tokens` | 整数 | 输入和输出的 token 数。 |
| `actions`、`response` | 数值二维数组 | 以 30 Hz 输出 50 步动作。`joint` 每行包含与关节反馈排列方式和单位一致的关节指令。`tcp` 每行包含各臂的绝对目标 `[x, y, z, rx, ry, rz, gripper]`，位姿单位同上。双臂数据先列左臂，再列右臂。 |
| `tcp_frame` | 字符串 | `canonical_contact_in_each_arm_base`，标识 `actions` / `response` 或 `tcp_targets` 中 TCP 行的坐标系。 |
| `state_space` | 字符串 | 输入状态空间（TCP 输出与 SO101 返回）。 |
| `thinking`、`answer` | 字符串 | `cot` 请求返回的思考文本与行动计划（同时提供 `thinking` 的别名 `cot`/`cot_text`，以及成功时为 `false` 的 `thinking_truncated`/`answer_truncated`）。 |
| `tcp_targets` | 数值二维数组 | `joint` 路由中对应关节指令的 50 步绝对 TCP 目标。 |
| `joint_commands` | 数值二维数组 | `tcp` 请求开启 `include_joint_commands=true` 时附加返回的关节轨迹。 |
| `ik_hold_steps`、`policy_steps` | 整数、数值 | 生成关节指令时返回。前者为轨迹末尾的保持步数，后者为 IK 规划器推进的策略步数，可含小数。保持期间重复最后一条可用的关节指令。如果 IK 规划器未能推进，则保持初始关节姿态。 |
| `tcp_anchor`、`tcp_delta`、`ik` | 数组、二维数组、对象 | `include_ik_diagnostics=true` 时返回由实测状态确定的 TCP 锚点和策略输出的相对动作。运行 IK 时，`ik` 还包含规划进度和验证误差。 |
| `step`、`history_steps`、`history_frames_per_view` | 整数、整数数组、对象 | 当前动作步、选中的历史步以及各相机选中的历史帧数。 |
| `history_ages_s`、`history_pixel_sha256`、`current_pixel_sha256` | 数值数组、对象、对象 | `include_history_diagnostics=true` 时返回所选历史帧的帧龄（秒）和各相机的 RGB 像素哈希数组。对于 `nexarm`，还会返回各相机当前帧的 RGB 像素哈希。 |
| `checkpoint_step`、`worker`、`cot_generated_tokens` | 整数 | 加载的权重步数、服务 worker 编号与生成的 Thinking token 数。 |
| `timings` | 对象 | 包含模型推理耗时（`total_ms`）、工作进程耗时（`worker_ms`）、服务端耗时（`server_ms`）和 token 计数。运行 IK 时还包含 `ik_ms`。所有耗时均以毫秒为单位。 |

TCP 响应中的 `eef_rotation_format` 和 `eef_action_rotation_format` 均为 `rotation_vector`，表示姿态采用旋转向量。输入位姿时还会返回 `eef_state_rotation_format`。使用 ARX5 原生 EEF 反馈的 TCP 请求会返回 `eef_state_frame`。SO101 的响应包含 `image_keys` 和 `tcp_gripper_unit`，使用关节反馈时还包含 `joint_units` 和 `calibration_sha256`。

以下 PiperX 响应示例仅展示第一步动作，数值保留 6 位小数。完整的 `actions` 包含 50 行，每行 14 个数值。

```json
{
  "mode": "no_cot",
  "robot": "piperx",
  "output": "tcp",
  "enable_cot": false,
  "state_space": "joint",
  "tcp_frame": "canonical_contact_in_each_arm_base",
  "actions": [[0.293911, -0.053864, 0.593578, -0.087076, -0.317631, -0.324660, 0.022809,
                0.329780, -0.007487, 0.593092, -0.044924, -0.317091, -0.144394, 0.036943]]
}
```

错误响应以 JSON 格式返回，例如 `{"error":"expected 14 finite state values"}`。

| HTTP 状态码 | 原因 |
| --- | --- |
| `400 Bad Request` | JSON、Multipart 格式、路由字段、图像输入或实测状态无效。 |
| `404 Not Found` | 路径中的推理模式、机型配置或输出空间未知。 |
| `408 Request Timeout` | 请求体上传超时。 |
| `413 Content Too Large` | 请求体或 part 数量超限。 |
| `429 Too Many Requests` | 并发请求数达到上限。 |
| `500 Internal Server Error` | 运行时内部推理失败（含 Thinking 输出不完整）。 |
| `503 Service Unavailable` | 运行时繁忙/不可用，或加载策略不支持请求的模式或机型。 |

</details>

使用完成后停止服务：

```bash
docker stop --time 180 dexinf-dm1
```

## 训练

DM1-Flash 的监督微调（SFT）代码与微调教程将在后续更新中发布。

## 社区与支持

- 了解更多 Dexmal 产品与模型动态，请访问 [Dexmal 官网](https://www.dexmal.com/)。
- 获取 DM 模型权重，请访问 [Dexmal Hugging Face](https://huggingface.co/Dexmal)。
- 如果你在使用中遇到问题，欢迎通过 [GitHub Issues](https://github.com/dexmal/opendm/issues) 反馈。
- 如需进一步沟通，也可以扫描[微信二维码](docs/image/wechat.jpeg)与我们联系。

我们将持续开放更多模型权重、技术文档和示例。如果这个项目对你有帮助，欢迎在 GitHub 上给我们一颗星 [![GitHub](https://img.shields.io/github/stars/dexmal/opendm?color=5B5BD6)](https://github.com/dexmal/opendm)，你的支持是我们前进的动力。

## 许可

本项目采用 [Apache-2.0 许可证](LICENSE)。
