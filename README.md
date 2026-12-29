# OpenDM

![DM1-Flash: Towards Dexterous Intelligence](docs/image/dm1-flash-header.jpg)

<p align="center">
  <a href="https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf"><img src="https://img.shields.io/badge/%F0%9F%93%84-Tech_Report-b31b1b" alt="Tech Report"></a>
  <a href="https://www.dexmal.com/blog/dm1-flash"><img src="https://img.shields.io/badge/📖-Tech_Blog-blue" alt="Tech Blog"></a>
  <a href="https://huggingface.co/Dexmal/DM1-Flash"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow" alt="Hugging Face"></a>
  <a href="https://www.modelscope.cn/models/Dexmal/DM1-Flash"><img src="https://img.shields.io/badge/%F0%9F%A4%96-ModelScope-624AFF" alt="ModelScope"></a>
  <a href="https://maas.dexmal.com/"><img src="https://img.shields.io/badge/MaaS-Online-brightgreen.svg" alt="MaaS"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  English | <a href="README.zh-CN.md">简体中文</a>
</p>

## DM1-Flash: Towards Dexterous Intelligence

**DM1-Flash** is a lightweight 5B-parameter robot foundation model from Dexmal that unifies reasoning and dexterous manipulation within a single policy. It learns both *what to do* and *how to move* from robot demonstrations paired with the reasoning behind each action. DM1-Flash can interpret text in the scene, reason through multistep tasks, and execute precise movements while correcting errors through visual feedback. A unified action representation enables zero-shot generalization across diverse robot embodiments. The same model supports both Thinking mode for explicit reasoning and Non-Thinking mode for low-latency action generation.

> [!NOTE]
> Looking for **DM0.5**? See the [DM0.5 documentation](docs/en/README.dm05.md) for pretrained weights, inference, and SFT guides, or browse the [v0.1.0 release tag](https://github.com/dexmal/opendm/tree/v0.1.0).

## 🔥 News

- [2026-12-28] **Dexmal × vLLM** — **Native DM1-Flash support** is now available in vLLM-Omni, with both Thinking and Non-Thinking modes on a single GPU. See the [vLLM-Omni deployment guide](https://huggingface.co/Dexmal/DM1-Flash#deploy-with-vllm-omni).
- [2026-12-28] 🚀 **DM1-Flash is officially released!** A 5B robot foundation model unifying Thinking and dexterous manipulation across robot embodiments. Read [DM1-Flash: Towards Dexterous Intelligence](https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf), or explore the [tech blog](https://www.dexmal.com/blog/dm1-flash), [Benchmark Results](#benchmark-results), and [Quick Start](#quick-start).
- [2026-10-12] Updated the [RoboTwin2.0 SFT recipe](playground/dm05_robotwin2.py) with weighted multi-task sampling, native 14D state/action normalization followed by padding, task/subtask prompt handling.
- [2026-10-06] 🤗 **DM0.5 is now officially supported in Hugging Face LeRobot!** This integration brings DM0.5 to the LeRobot ecosystem, making it more accessible to the robotics community. Get started with the [LeRobot guide](https://huggingface.co/docs/lerobot/main/en/dm05).
- [2026-09-23] Open-sourced the [OpenDM policy](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/OpenDM) in XPolicyLab, including RoboDojo data conversion, DM05-MEM memory SFT, and simulation evaluation of the released DM05-MEM-Robodojo-Sim model.
- [2026-09-15] 🏆 **KDDI Research's VLA-DM0.5 topped** the [RoboChallenge Table30 V2](https://robochallenge.cn/) leaderboard. The model was fine-tuned from DM0.5.
- [2026-09-14] 🏆 **DM0.5 ranked first** in Instruction Following, Spatial Reasoning, Robustness, and General Manipulation on [RoboColiseum](https://robocoliseum.ai/leaderboard), making it the only model to sweep all four leaderboards.

<details>
<summary>Earlier DM0.5 updates (2026-07 – 2026-08)</summary>

- [2026-08-26] Released [DM05-MEM-Robodojo-Sim](https://huggingface.co/Dexmal/DM05-MEM-Robodojo-Sim), a fine-tuned model for ARX X5 bimanual manipulation tasks in RoboDojo-Sim. See [XPolicyLab PR #101](https://github.com/XPolicyLab/XPolicyLab/pull/101) for evaluation integration.
- [2026-08-25] 🏆 **DM0.5 topped** the [RoboDojo-Sim](https://robodojo-benchmark.com/) leaderboard, achieving an overall score of 24.90 and an average success rate of 19.34%, with a particularly pronounced lead in the Memory track.
- [2026-08-03] Published the [physical robot modification guide](docs/en/robot_platforms.md) for AgileX COBOT Magic and DOS-W1, documenting camera changes and the robot-name mapping used by the algorithm.
- [2026-07-24] DM0.5 has added the SO101 pick cube fine-tuned checkpoint and the LoRA SFT workflow. See the [DM05 SO101 LoRA Training Guide](docs/en/dm05_so101_lora_training.md).
- [2026-07-17] DM0.5 has open-sourced the RoboTwin2.0 generalist model checkpoint, along with the supervised fine-tuning (SFT) code built upon the DM0.5 pretrained model. See the [DM05 RoboTwin2.0 Training and Evaluation Guide](docs/en/dm05_robotwin2.md).
- [2026-07-09] DM0.5 is officially released. Read the [technical blog](https://www.dexmal.com/blog/dm0.5/index_en.html) for more details.

</details>

## Benchmark Results

Unless otherwise noted, all **DM1-Flash** results below use the same 5B model in **Thinking** mode.

### Public Robotics Benchmarks

#### RoboChallenge Zero

Real-world zero-shot comparison across 8 tasks (4 single-arm, 4 bimanual) against 11 frontier models.

| Model | SR &uarr; | Mean Time (s) &darr; |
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

Simulation benchmark (42 tasks) comparing zero-shot generalist models and benchmark-specific fine-tuned policies. Dashes indicate unreported results.

| Model | Setting | Score &uarr; | SR &uarr; |
| :--- | :--- | ---: | ---: |
| Claude Fable 5.2 | Zero-shot | 64.90 | &mdash; |
| **DM1-Flash (5B)** | **Zero-shot** | **44.41** | **35.03%** |
| Claude Opus 5.5 | Zero-shot | 39.40 | &mdash; |
| GPT-6 Astra | Zero-shot | 28.97 | 22.48% |
| Claude Fable 5.1 | Zero-shot | 27.60 | &mdash; |
| DeepSeek V4.1 Flash | Zero-shot | 2.99 | 1.92% |
| GPT-5.5 | Zero-shot | 1.13 | 0.88% |
| PhysBrain-1.5-VLA-3B | Fine-tuned | 50.47 | 45.78% |
| GigaBrain-0.8-WAM-Preview | Fine-tuned | 45.38 | 39.43% |
| WALL-WM-2.0-Preview | Fine-tuned | 44.80 | 38.51% |
| Era0 | Fine-tuned | 43.80 | 38.58% |
| WorldScape Policy 2.5-Preview | Fine-tuned | 42.45 | 36.05% |
| Motubrain 2.0 | Fine-tuned | 41.28 | 33.91% |
| DM0.5 | Fine-tuned | 24.90 | 19.34% |
| &pi;<sub>0.5</sub> | Fine-tuned | 11.41 | 6.91% |

#### LIBERO-PRO

Zero-shot DM1-Flash compared against policies fine-tuned for LIBERO across 40 tasks and 5 perturbation types (10,000 episodes).

| Model | Setting | SR &uarr; |
| :--- | :--- | ---: |
| **DM1-Flash (5B)** | **Zero-shot** | **75.14%** |
| RageVLA n1 | Fine-tuned | 73.00% |
| GeoMerge-OPD | Fine-tuned | 67.30% |
| AT-RoPE | Fine-tuned | 59.40% |
| PreWAM | Fine-tuned | 58.70% |
| SafeRobo CPT | Fine-tuned | 57.11% |
| OpenWAM-&alpha; | Fine-tuned | 55.71% |
| Faster-WAM | Fine-tuned | 54.50% |
| &pi;<sub>0.5</sub> | Fine-tuned | 53.20% |

#### RoboLab

Zero-shot DM1-Flash compared against robot policies on the 120-task RoboLab leaderboard.

| Model | Setting | SR &uarr; |
| :--- | :--- | ---: |
| **DM1-Flash (5B)** | **Zero-shot** | **61.25%** |
| TG-WGI-RSI | Leaderboard | 61.00% |
| FLUX-mimic-x | Leaderboard | 54.60% |
| Lakeside | Leaderboard | 51.00% |
| Cosmos3-Nano-Policy | Leaderboard | 36.80% |
| &pi;<sub>0.5</sub> | Leaderboard | 28.00% |
| DreamZero | Leaderboard | 25.70% |
| &pi;<sub>0</sub>-FAST | Leaderboard | 15.50% |
| GR00T N1.6 | Leaderboard | 7.20% |

#### LocoManiLab (Downstream SFT)

Evaluation on LocoManiLab after supervised fine-tuning (SFT) for humanoid mobile manipulation on a simulated Unitree G1.

| Model | Policy Generalization SR &uarr; | Domain Randomization SR &uarr; |
| :--- | ---: | ---: |
| [**DM1-Flash-LocoManiLab**](https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab) | **50.26%** | **80.57%** |
| XR-1 | 47.90% | 69.00% |
| DM0.5 | 42.70% | 70.20% |
| &pi;<sub>0.5</sub> | 36.50% | 60.50% |

### Vision-Language Understanding and Spatial Reasoning

Zero-shot scores (0&ndash;100, higher is better) across 13 public vision-language benchmarks. Each benchmark contributes equally to the overall average; see the [technical report](https://www.dexmal.com/blog/dm1-flash) for the full 13-benchmark breakdown.

| Dimension | DM1-Flash<br>(5B) | PhysBrain 1.5<br>(8B) | Hy-E-VLM-1.0<br>(30B-A3B) | Claude Fable 5.2<br>(High) | GPT-6.3 Astra<br>(High) | Gemini 4 Neon<br>(High) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Referring &amp; Affordance (5) | **77.78** | 76.88 | 73.56 | 66.65 | 82.10 | 83.92 |
| Spatial Placement (4) | **74.99** | 66.30 | 63.28 | 72.07 | 85.98 | 90.55 |
| 3D Spatial Reasoning (1) | **85.05** | 86.20 | 70.00 | 84.19 | 94.48 | 95.90 |
| General &amp; Embodied QA (3) | **73.07** | 76.90 | 79.27 | 68.62 | 89.97 | 82.96 |
| **Average (13)** | **76.39** | 74.35 | 71.44 | 70.12 | 86.06 | 86.66 |

## Models

| Model | Description | Checkpoint |
| --- | --- | --- |
| DM1-Flash | 5B lightweight robot foundation model unifying reasoning and cross-embodiment dexterous manipulation | [🤗 Hugging Face](https://huggingface.co/Dexmal/DM1-Flash) / [🤖 ModelScope](https://www.modelscope.cn/models/Dexmal/DM1-Flash) |
| DM1-Flash-LocoManiLab | LocoManiLab fine-tuned (SFT) DM1-Flash model for Unitree G1 humanoid mobile manipulation | [🤗 Hugging Face](https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab) / [🤖 ModelScope](https://www.modelscope.cn/models/Dexmal/DM1-Flash-LocoManiLab) |
| DM0.5 | Generalist VLA model (see [DM0.5 documentation](docs/en/README.dm05.md) for fine-tuned checkpoints) | [🤗 Hugging Face](https://huggingface.co/collections/Dexmal/dm05) / [🤖 ModelScope](https://www.modelscope.cn/collections/Dexmal/DM05) |

## Quick Start

DM1-Flash inference runs on [**Dexinf**](https://github.com/dexmal/dexinf), a companion open-source Rust/CUDA inference framework providing a multi-robot HTTP API.

### Requirements

```text
System requirements:
Linux x86-64
NVIDIA GPU
NVIDIA Driver (CUDA 12.8-compatible)
Docker
NVIDIA Container Toolkit
~20 GiB additional host RAM (for first-startup weight verification)

Supported GPUs:
NVIDIA GeForce RTX 4090, RTX PRO 6000 Blackwell, or H100 80GB HBM3
```

`serve-checkpoint` automatically detects the visible GPU. The example below was tested on an RTX 4090.

### 1. Pull the runtime and download the model

Download the complete model directory, including the weights, configs, tokenizer, chat template, and normalization statistics. [Install the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)

```bash
DEXINF_RUNTIME_IMAGE=dexmal/dexinf:runtime-0.1.1
docker pull "$DEXINF_RUNTIME_IMAGE"
hf download Dexmal/DM1-Flash --local-dir ./dm1-flash
DM1_FLASH_DIR="$(realpath ./dm1-flash)"
```

If you already have the complete checkpoint, set `DM1_FLASH_DIR` to its absolute path.

### 2. Start the inference server

Run these commands in the same terminal.

```bash
docker run --pull=never --rm -d --name dexinf-dm1 --gpus 'device=0' \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$DM1_FLASH_DIR",dst=/models/dm1-flash,readonly \
  "$DEXINF_RUNTIME_IMAGE" serve-checkpoint --model /models/dm1-flash --candidate

curl -fsS --retry 60 --retry-all-errors --retry-delay 3 --retry-max-time 180 \
  http://127.0.0.1:8000/ready
```

The example above uses GPU `0`, mounts the model directory read-only into the container, and serves on `http://127.0.0.1:8000`. For lower-latency multi-GPU tensor parallelism (`--dm1-tp` supports `1`, `2`, `4`, `8` identical GPUs), e.g., on two GPUs, replace `--gpus 'device=0'` with `--gpus '"device=0,1"'` and `--candidate` with `--candidate --dm1-tp 2`.

### 3. Send an inference request

Use `POST /v1/infer` and select the mode, robot and output in the request body. Both examples use the synthetic observation under `examples/piperx/` in the downloaded model directory. Send images in head, left wrist, right wrist order. The state lists the left arm first, with six joint angles in radians and one gripper opening in metres per arm.

**Send multipart with curl**

```bash
(
  cd "$DM1_FLASH_DIR/examples/piperx" &&
  curl -fsS http://127.0.0.1:8000/v1/infer \
    -F mode=no_cot -F robot_type=piperx -F output=tcp -F state_space=joint \
    -F 'text=pick up the blue block' -F 'states=<states.json' \
    -F image=@head.png -F image=@left.png -F image=@right.png
)
```

**Send JSON with the Python standard library**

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

Read `actions` in the JSON response for 50 action steps. PiperX TCP output has 14 values per step, with absolute targets in each arm’s base frame. Set `mode` to `cot` to also receive `thinking` and `answer`.

Change `robot_type` on `POST /v1/infer` to switch among all 9 built-in robot profiles (`piperx`, `franka`, `so101`, `aloha`, `arx5`, `yam`, `dosw1`, `nexarm`, `so101_nexarm`). Expand the reference below or query `GET /{robot}/metadata` for camera order, units, and calibration requirements (legacy `/process_frame` routes remain supported).

<details>
<summary>Full HTTP request, camera/state profiles, and response schema</summary>

**Request body fields and defaults**

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `no_cot` | `no_cot` generates actions directly. `cot` enables Thinking. |
| `robot_type` | `piperx` | See the camera and state table below for all nine profiles. |
| `output` | `tcp` | `tcp` returns absolute TCP targets. `joint` requires joint input and runs server-side IK. `eef` requires native EEF input. |
| `state_space` | `joint` | Coordinates of the measured state (`joint` for measured joints, `tcp` for canonical contact pose, `eef` for native end-effector pose). Defaults to `eef` for native EEF output; specify explicitly when joint and TCP input widths match. |

To configure server defaults, pass `-e` before the Docker image name for each of `DEXINF_DM1_DEFAULT_MODE`, `DEXINF_DM1_DEFAULT_ROBOT_TYPE`, `DEXINF_DM1_DEFAULT_OUTPUT` and `DEXINF_DM1_DEFAULT_STATE_SPACE`. Explicit request fields take precedence.

JSON takes a numeric `states` array and an `images` array of Base64 PNG or JPEG strings in camera order. The OpenDM `observation` object also works with `prompt`, `state`, `robot_type`, `control_mode` and an `images` object keyed by consecutive strings starting at `"1"`. Use `sampling.seed` for repeatability. DM1 fixes `sampling.num_steps` at 10 and ignores `speed`.

**Multipart request fields**

| Field | Type | Constraints and purpose |
| --- | --- | --- |
| `text` | String, required | Task instruction, 1–4096 characters after trimming whitespace. |
| `states` | JSON array as text, required | Measured state synchronized with the images. Supply the specified number of finite numeric values. For curl, `-F 'states=<states.json'` sends the file contents as a text field. |
| `image` | File, required and repeatable | Send one synchronized RGB PNG or JPEG per camera in the order below, up to 8 MiB per image. |
| `tcp_frame` | String, optional | With canonical TCP feedback, the accepted frame name is `canonical_contact_in_each_arm_base`. |
| `image_keys` | JSON string array as text, optional | Camera names in the order of the `image` parts, e.g. `["head","left_wrist","right_wrist"]`. Use the table order. For `nexarm`, explicit keys can identify a different upload order. |
| `joint_units`, `calibration`, `calibration_sha256` | Text fields, conditional | See the SO101 and SO101–NexArm joint input requirements below. |
| `include_joint_commands` | Boolean text, defaults to `false` | Set to `true` on a TCP request with explicit `state_space=joint` to also run IK and return joint commands. |
| `session_id` | String, optional | Observation history session ID, up to 256 characters after trimming. Reuse it with the same mode and robot across requests in one episode. |
| `current_action_step` | Non-negative integer as text | Required with a nonempty `session_id`. Count steps at 30 Hz. Defaults to `0` without a session. |
| `memory_enabled`, `reset_memory` | Boolean text, defaults to `true`, `false` | Use `memory_enabled=false` to skip stored observations, or `reset_memory=true` to clear history for this session. |
| `include_ik_diagnostics` | Boolean text, defaults to `false` | Returns the TCP anchor and relative actions, plus IK details when IK runs. |
| `include_history_diagnostics` | Boolean text, defaults to `false` | Returns the ages and pixel SHA-256 hashes of the selected history frames. |

Use `true` or `false` for Boolean fields. The two short endpoints accept up to 96 MiB per request. Current observations allow up to 32 fields with up to 512 KiB per text field. Each image can contain up to 3,686,400 pixels, and all views together can use up to 32 MiB when decoded to RGB. This runtime uses 10 diffusion steps and `tcp_state_mode=no_state`. It uses the measured state to convert the model's relative actions into absolute targets.

**Camera order and state dimensions**

| `robot_type` | Camera order | `joint` values | `tcp` or `eef` values |
| --- | --- | ---: | ---: |
| `dosw1`, `aloha`, `yam`, `arx5`, `piperx` | `head`, `left_wrist`, `right_wrist` | 14 | 14 |
| `so101_nexarm` | `head`, `left_wrist`, `right_wrist` | 12 | 14 |
| `nexarm` | `left`, `right`, `top`, `wrist` | 6 | 7 |
| `franka` | `camera1`, `camera2`, `wrist` | 8 | 7 |
| `so101` | `top`, `wrist` | 6 | 7 |

Call `GET /{robot}/metadata` for camera names, output shapes, end-effector frames, and per-arm joint and gripper units and limits. Dual-arm states list the left arm first. PiperX joint input contains six joint angles in radians followed by the gripper opening in metres per arm. For `tcp` and `eef` state input, supply `[x, y, z, rx, ry, rz, gripper]` per arm in that arm's base frame. Position is in metres, orientation is a rotation vector in radians, and each arm's `tcp_gripper_unit` and `tcp_gripper_max` specify the gripper units and range. For ARX5, `state_space=eef` uses `eef_link` for each arm.

- For `so101` joint input, `joint_units` accepts `lerobot_degrees` (default), `urdf_radians`, or `lerobot_normalized`. With `lerobot_normalized`, send a `calibration` JSON object keyed by `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper`. Each entry has integer `range_min`, `range_max`, and `drive_mode`. The range must satisfy `0 <= range_min < range_max <= 4095`, and `drive_mode` must be `0` or `1`.
- For `so101_nexarm` joint input, send `joint_units={"left":"lerobot_degrees","right":"urdf_radians"}` and pass the `calibration_sha256` JSON object returned by `GET /so101_nexarm/metadata` in the form field of the same name.

To supply observation history, call `start_episode` at the beginning of an episode, `push_history_frame` to upload observations, and `end_episode` after the last inference. Use the same mode, robot and `session_id` throughout. For example, pair `/no_cot/piperx/tcp/start_episode` with `/v1/infer` using the corresponding body fields. Use `logical_action_step` for history uploads and `current_action_step` for inference, both at 30 Hz. The runtime selects uploaded frames for up to 16 one-second history slots.

**HTTP 200 JSON response for the two short paths**

| Field | Type | When present and what it means |
| --- | --- | --- |
| `mode`, `robot`, `output`, `enable_cot` | Strings, Boolean | Inference mode, robot profile, output space, and whether Thinking was enabled. |
| `metadata.latency_ms` | Number | Inference latency in milliseconds, including queue time. |
| `input_tokens`, `output_tokens` | Integers | Input and output token counts. |
| `actions`, `response` | Array of numeric arrays | 50 time steps at 30 Hz. For `joint`, rows contain joint commands in the same layout and units as joint feedback. For `tcp`, rows contain absolute `[x, y, z, rx, ry, rz, gripper]` targets per arm with the pose units above. Dual-arm rows list the left arm first. |
| `tcp_frame` | String | `canonical_contact_in_each_arm_base` identifies the frame of the TCP rows in `actions` / `response` or `tcp_targets`. |
| `state_space` | String | Input state space, returned for TCP output and for SO101. |
| `thinking`, `answer` | Strings | Thinking text and answer, returned on `cot` requests. The response also includes `cot` and `cot_text` aliases for `thinking`, plus `thinking_truncated` and `answer_truncated`, both `false` on success. |
| `tcp_targets` | Array of numeric arrays | The 50 absolute TCP targets underlying the joint commands, returned on the `joint` route. |
| `joint_commands` | Array of numeric arrays | Additional joint trajectory on `tcp` requests with `include_joint_commands=true`. |
| `ik_hold_steps`, `policy_steps` | Integer, number | Returned when joint commands are generated. The first counts hold steps at the end of the trajectory. The second is the number of policy steps the IK planner advanced and can be fractional. Hold steps repeat the last usable joint command or hold the initial joint pose if IK makes no progress. |
| `tcp_anchor`, `tcp_delta`, `ik` | Array, array of arrays, object | With `include_ik_diagnostics=true`, returns the TCP anchor derived from the measured state and the relative policy actions. When IK runs, `ik` also reports planner progress and verification errors. |
| `step`, `history_steps`, `history_frames_per_view` | Integer, integer array, object | Current action step, selected history steps, and selected frame counts by camera. |
| `history_ages_s`, `history_pixel_sha256`, `current_pixel_sha256` | Numeric array, objects | With `include_history_diagnostics=true`, returns selected frame ages in seconds and an array of RGB pixel hashes for each camera. For `nexarm`, also returns one current-frame RGB pixel hash per camera. |
| `checkpoint_step`, `worker`, `cot_generated_tokens` | Integers | Loaded checkpoint step, serving worker index, and number of generated Thinking tokens. |
| `timings` | Object | Includes model time (`total_ms`), worker time (`worker_ms`), and server time (`server_ms`) in milliseconds, plus token counts. Includes `ik_ms` when IK runs. |

TCP responses identify the pose rotation representation as `rotation_vector` in `eef_rotation_format` and `eef_action_rotation_format`, plus `eef_state_rotation_format` for pose input. TCP requests with ARX5 native EEF feedback return `eef_state_frame`. SO101 responses include `image_keys` and `tcp_gripper_unit`, plus `joint_units` and `calibration_sha256` for joint feedback.

The PiperX quick-start response below shows the first action row rounded to six decimal places. The full `actions` array contains 50 rows of 14 values each.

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

The API returns errors as JSON such as `{"error":"expected 14 finite state values"}`.

| HTTP status | Cause |
| --- | --- |
| `400 Bad Request` | Invalid JSON, multipart data, routing fields, camera inputs, or measured state. |
| `404 Not Found` | Unknown mode, robot profile, or output value in the request path. |
| `408 Request Timeout` | The upload exceeded the configured request body deadline. |
| `413 Content Too Large` | The request exceeded a body size or part count limit. |
| `429 Too Many Requests` | Too many concurrent requests. |
| `500 Internal Server Error` | Inference failed inside the runtime, including an incomplete Thinking result. |
| `503 Service Unavailable` | The runtime is busy or unavailable, or the loaded policy does not offer the requested mode or robot. |

</details>

Stop the service when finished:

```bash
docker stop --time 180 dexinf-dm1
```

## Training

Supervised fine-tuning (SFT) code and recipes for DM1-Flash will be released in an upcoming update.

## Community and Support

- Learn more about Dexmal products and model updates on the [Dexmal website](https://www.dexmal.com/).
- Access DM model weights on [Dexmal Hugging Face](https://huggingface.co/Dexmal).
- If you run into issues, please open a report on [GitHub Issues](https://github.com/dexmal/opendm/issues).
- For further discussion, you can also scan the [WeChat QR code](docs/image/wechat.jpeg) to reach us.

We will continue to release more model weights, technical documentation, and examples. If this project is helpful to you, please consider giving us a star on GitHub [![GitHub](https://img.shields.io/github/stars/dexmal/opendm?color=5B5BD6)](https://github.com/dexmal/opendm). Your support keeps us moving forward.

## License

This project is licensed under the [Apache-2.0 License](LICENSE).
