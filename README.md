# drama3-studio

`drama3-studio` 是面向 **Fish Audio Drama 3（35B-A3B MoE，44.1 kHz 10 码本）** 的单仓库自训练与跨显卡自部署工程。系统采用零 `torch` 依赖的薄核心探测与路由架构，按硬件档位和运行平台自动分配推理后端与隔离虚拟环境，对外暴露统一的 `/health`、`/v1/tts` 与 OpenAI 兼容 `/v1/audio/speech` 服务。

## 目录结构与正交配置

- [cli.py](file:///mnt/d/LEARNING/vibeproject/drama3/cli.py)：统一命令行入口（`probe` / `setup` / `serve` / `prep-data` / `train` / `export`）。
- [core/detector.py](file:///mnt/d/LEARNING/vibeproject/drama3/core/detector.py)、[core/resolver.py](file:///mnt/d/LEARNING/vibeproject/drama3/core/resolver.py)、[core/env_manager.py](file:///mnt/d/LEARNING/vibeproject/drama3/core/env_manager.py)：零 `torch` 硬件探测、Profile + Env 二维正交合并、`uv` 隔离环境管理（`.venvs/sglang`、`.venvs/train`、`.venvs/mlx` 与 `bin/audiocpp_server`）。
- [configs/profiles/](file:///mnt/d/LEARNING/vibeproject/drama3/configs/profiles/g4_a100_80g_fp8.yaml)：按显存与 SM 架构划分的 6 档推理方案。
- [configs/envs/](file:///mnt/d/LEARNING/vibeproject/drama3/configs/envs/local_pc.yaml)：Colab、本地电脑、Linux 服务器的路径、网络与隧道覆写配置。
- [configs/training/](file:///mnt/d/LEARNING/vibeproject/drama3/configs/training/lora_35b_a100.yaml)：35B 全底座微调、L4 剪枝底座微调与 MoE 语种专家剪枝配置。
- [server/gateway.py](file:///mnt/d/LEARNING/vibeproject/drama3/server/gateway.py)、[server/guardrails.py](file:///mnt/d/LEARNING/vibeproject/drama3/server/guardrails.py)：统一 FastAPI 网关与输出波形静音检测/重试护栏。

## 显卡自动路由矩阵

| 优先级 | 触发条件 | Profile | 推理后端 | 默认模型 / 策略 |
|---:|---|---|---|---|
| 1 | NVIDIA，VRAM >= 46 GB 且 SM >= 80 | `g4_a100_80g_fp8` | `sglang_omni` | `fishaudio/drama-3`（官方 FP8） |
| 2 | NVIDIA，32 GB <= VRAM < 46 GB 且 SM >= 80 | `a100_40g_int4` | `sglang_omni` | `fishaudio/drama-3-int4`（GPTQ Marlin 4-bit） |
| 3 | NVIDIA，22 GB <= VRAM < 32 GB | `l4_24g_gguf` | `audio_cpp_gguf` | `pentacoxian-dev/drama3-expressive-medium-GGUF` 或 64 专家剪枝版 |
| 4 | NVIDIA，12 GB <= VRAM < 22 GB（含 T4 SM 75） | `t4_16g_gguf` | `audio_cpp_gguf` | `pentacoxian-dev/drama3-small-GGUF`（规避 Marlin SM >= 80 限制） |
| 5 | NVIDIA，7.5 GB <= VRAM < 12 GB 且系统 RAM >= 30 GB | `gpu_8g_offload` | `audio_cpp_gguf` | Attention / Shared Expert / Audio Decoder / Codec 驻留显存，256 路由专家卸载至内存 |
| 6 | Apple Silicon（`arm64` macOS）且统一内存 >= 30 GB | `mac_mlx` | `mlx` | `mlx-community/fish-audio-drama-3-4bit`（`mlx-audio>=0.6.2`） |

## 中文网页导播台（Web Studio UI）

系统在网关根路径 `/` 内置了纯中文交互控制台（[server/static/index.html](file:///mnt/d/LEARNING/vibeproject/drama3/server/static/index.html)），包含多角色台词与表演标签合成台、44.1 kHz 波形与静音护栏监听、四态历史任务表、微调与 GGUF 导出命令生成器，以及硬件路由诊断面板。

- **零显存要求立即预览界面（无需下载 37GB 模型权重）**：
  ```bash
  .venv/bin/python cli.py ui --port 8080
  # 等价于：.venv/bin/python cli.py serve --demo --port 8080
  ```
  启动后在浏览器打开 `http://127.0.0.1:8080`。
- **连接真实推理后端启动网页台**：
  ```bash
  .venv/bin/python cli.py ui --live --port 8080
  ```

## 平台一键启动指南

### 1. Google Colab

直接打开 [notebooks/colab_bootstrap.ipynb](file:///mnt/d/LEARNING/vibeproject/drama3/notebooks/colab_bootstrap.ipynb)，依次执行 4 个单元格；或在 Colab 终端执行：

```bash
uv pip install --system -e .
python cli.py probe || true
python cli.py serve --demo --tunnel --port 8080   # 零权重快速预览中文界面
# python cli.py setup && python cli.py serve --tunnel --port 8080  # 真实模型推理
```

- Notebook 单元格 1 默认跳过 `drive.mount`（或捕获 `ValueError: mount failed` 并降级使用 `/content/checkpoints`），避免 VS Code / 受限环境下中断执行；如需跨会话缓存权重，在浏览器 Colab 中将 `MOUNT_DRIVE` 设为 `True`。
- Colab 环境下已挂载 `/content/drive/MyDrive` 时，模型权重缓存自动指向 `/content/drive/MyDrive/drama3-studio/checkpoints`；虚拟环境固定保留在 `/content/drama3_venvs`，日志写入 `/content/logs/gateway.log`，`serve` 默认后台启动不阻塞单元格，传入 `--tunnel` 时自动下载 `cloudflared` 并输出公网访问链接。

### 2. 个人电脑（Windows / WSL2 / macOS）

```bash
uv venv .venv --python 3.11 --link-mode=copy
uv pip install --python .venv/bin/python --link-mode=copy -e .
.venv/bin/python cli.py probe
.venv/bin/python cli.py setup
.venv/bin/python cli.py serve --port 8080
```

- **Windows 原生环境**：检测到 `sglang_omni`（如 A100/G4）时系统会直接拦截报错，需切入 WSL2 或显式指定 `--profile l4_24g_gguf` / `--profile gpu_8g_offload` 走原生 `audio.cpp` 后端。
- **Apple Silicon macOS（>= 32 GB 统一内存）**：自动匹配 `mac_mlx` 并在 `.venvs/mlx` 中安装 `mlx-audio>=0.6.2`。

### 3. Linux 服务器

```bash
export DRAMA3_CACHE_DIR=/data/drama3_cache
export CUDA_VISIBLE_DEVICES=0
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e .
.venv/bin/python cli.py setup
.venv/bin/python cli.py serve --env linux_server --port 8080
```

Docker 启动（基于 [Dockerfile](file:///mnt/d/LEARNING/vibeproject/drama3/Dockerfile)）：

```bash
docker build -t drama3-studio .
docker run --gpus all -p 8080:8080 -e DRAMA3_CACHE_DIR=/data/drama3_cache -v /data/drama3_cache:/data/drama3_cache drama3-studio
```

## 8GB 显存模式运行条件与约束

- `gpu_8g_offload` 强制要求系统可用物理内存 **>= 30 GB**（推荐 32 GB 及以上）；不足 30 GB 时 `probe` 与 `serve` 会直接拒绝启动并提示升级内存。
- 显存分配策略：`Attention`、`Shared Expert`、`Audio Decoder (Codebook-MTP)` 与 `Codec` 保留在 8 GB 显存内（`fish_drama3.codec_backend=same`）；40 层 × 256 个路由专家通过 `moe_cpu_expert_layers: 40` 全部卸载至系统内存运算，且参考音频编码启用分块参数 `fish_drama3.codec_encoder_chunk_samples: 131072` 防止编码阶段 OOM。
- `sglang_omni` 后端强制锁定 `--tts_engine.engine.attention_backend triton`（拒绝 `fa3`），并在网关层剥离 `seed`、避免默认注入 `top_k=30`、前置校验参考音频时长 <= 60 秒与 Prompt 行数 <= 8192。

## 自训练、专家剪枝与 GGUF 导出闭环

```bash
# 1. 初始化独立训练环境（.venvs/train）
.venv/bin/python cli.py setup --with-training

# 2. FFmpeg 44.1 kHz + EBU R128 响度归一化 + Silero VAD 切分 + 10 码本离线编码
.venv/bin/python cli.py prep-data --input-dir ./raw_audio --output-dir ./dataset

# 3. A100/G4 全量底座联合微调（LoRA lr=2e-4, Embedding lr=2e-5, Audio Decoder lr=5e-5）
.venv/bin/python cli.py train --config configs/training/lora_35b_a100.yaml --data-dir ./dataset --export-gguf

# 4. 独立合并导出 Safetensors 与单文件 GGUF
.venv/bin/python cli.py export --lora-dir ./checkpoints/lora_run --output-dir ./exported --to-gguf --quant q4_k_m

# 5. 将导出的 .gguf 下载至本地 8GB / T4 / L4 机器直接部署
.venv/bin/python cli.py serve --checkpoint ./exported/drama3-merged-q4_k_m.gguf --port 8080
```

当前自训练模块已阻断在 8 GB 与 T4 显卡上直接执行非冒烟训练，需在 A100 / G4（35B 原底座）或 L4（64 专家剪枝底座）训练后导出 GGUF 到低显存机器部署。

## 许可声明（Fish Audio Community License v1.0）

本项目代码遵循仓库许可协议；Fish Audio Drama 3 底座权重及其衍生微调/剪枝/量化权重均受 **Fish Audio Community License v1.0**（及上游 `fishaudio/drama-3` LICENSE / NOTICE）约束：允许科研与非商业用途，以及年营收低于 50 万美元的商业使用；未经 Fish Audio 单独授权，不得提供托管式/自助式 TTS 或语音克隆云服务，禁止未经授权克隆可识别自然人声音。
