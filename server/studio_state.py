"""In-memory take history, hardware context builder, and capability flags for the Chinese Web Studio."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from core.detector import detect_gpus
from core.resolver import DEFAULT_CONFIGS_DIR, ResolvedConfig
from runtime.demo_backend import synthesize_demo_speech_wav

TZ_BEIJING = timezone(timedelta(hours=8))


class StudioTakeStore:
    """Thread-safe/request-local store seeded with domain-authentic Drama 3 records."""

    def __init__(self) -> None:
        self._takes: list[dict[str, Any]] = []
        self._audio: dict[str, bytes] = {}
        self._seq = 5
        self._seed_initial_records()

    def _seed_initial_records(self) -> None:
        # 1. Active in-progress generation row
        # 2. Long realistic multi-character script filename
        # 3. Zero values (0 refs, 0.00s trimmed, 0 retries) + cross-timezone UTC+00:00
        # 4. Outlier record (4.82s trailing silence trimmed + 1 silent retry)
        # 5. Partial failure record (3/4 chunks done, chunk 3 blocked > 60s reference)
        take_long_wav = synthesize_demo_speech_wav(
            "<|speaker:0|> [sighs] 雨停之前我们必须离开旧码头。 <|speaker:1|> 再给我两分钟。"
        )
        take_zero_wav = synthesize_demo_speech_wav(
            "<|speaker:0|> 欢迎收听今晚的有声剧场，故事从一座海边灯塔开始。"
        )
        take_outlier_wav = synthesize_demo_speech_wav(
            "<|speaker:0|> [whispers] 不要回头，脚步声就在走廊尽头。"
        )

        self._audio = {
            "take_20261202_04": take_long_wav,
            "take_20261202_03": take_zero_wav,
            "take_20261202_02": take_outlier_wav,
        }

        self._takes = [
            {
                "id": "take_20261202_05",
                "filename": "scene08_harbor_chase_take05_streaming.wav",
                "text_preview": "<|speaker:0|> [sighs] 雨停之前我们必须离开旧码头。 <|speaker:1|> 再给我两分钟销毁底片。",
                "status": "in_progress",
                "status_label": "进行中",
                "ref_count": 2,
                "duration_sec": 8.64,
                "trimmed_silence_sec": 0.0,
                "retried_count": 0,
                "sample_rate": 44100,
                "created_at": "2026-12-02 12:34:18 UTC+08:00",
                "guardrail_note": "正在生成声学码本帧（已输出 112 / 186 帧）",
                "playable": False,
                "disabled_reason": "当前批次仍在解码合成中，完成后自动开放试听",
            },
            {
                "id": "take_20261202_04",
                "filename": "第07场_雨夜旧码头对峙_林默与苏晚双人情绪递进重录版_v3_take12_44k1_master.wav",
                "text_preview": "<|speaker:0|> [calm] 底片已经交出去了。 <|speaker:1|> [laughs] 你以为他们会信吗？",
                "status": "completed",
                "status_label": "已完成",
                "ref_count": 1,
                "duration_sec": 14.80,
                "trimmed_silence_sec": 0.24,
                "retried_count": 0,
                "sample_rate": 44100,
                "created_at": "2026-12-02 12:26:41 UTC+08:00",
                "guardrail_note": "波形通过（尾部常规停顿 0.24s 在阈值 1.50s 内）",
                "playable": True,
                "disabled_reason": None,
            },
            {
                "id": "take_20261202_03",
                "filename": "colab_a100_zero_shot_ep02.wav",
                "text_preview": "<|speaker:0|> 欢迎收听今晚的有声剧场，故事从一座海边灯塔开始。",
                "status": "completed",
                "status_label": "已完成",
                "ref_count": 0,
                "duration_sec": 6.40,
                "trimmed_silence_sec": 0.0,
                "retried_count": 0,
                "sample_rate": 44100,
                "created_at": "2026-12-02 04:11:39 UTC+00:00",
                "guardrail_note": "零样本随机音色；未触发静音重试或截断",
                "playable": True,
                "disabled_reason": None,
            },
            {
                "id": "take_20261202_02",
                "filename": "scene03_monologue_tail_guard.wav",
                "text_preview": "<|speaker:0|> [whispers] 不要回头，脚步声就在走廊尽头。",
                "status": "completed",
                "status_label": "护栏已修正",
                "ref_count": 1,
                "duration_sec": 5.15,
                "trimmed_silence_sec": 4.82,
                "retried_count": 1,
                "sample_rate": 44100,
                "created_at": "2026-12-02 12:08:05 UTC+08:00",
                "guardrail_note": "异常：首轮全静音 RMS 11.8 已重试 1 次；尾静音 4.82s 已截断至 0.15s",
                "playable": True,
                "disabled_reason": None,
            },
            {
                "id": "take_20261202_01",
                "filename": "ep09_longform_4chunks_batch.wav",
                "text_preview": "<|speaker:0|> 第一至四幕旁白长文本批量合成（共 4 段）",
                "status": "partial_failed",
                "status_label": "部分失败",
                "ref_count": 1,
                "duration_sec": 19.20,
                "trimmed_silence_sec": 0.0,
                "retried_count": 0,
                "sample_rate": 44100,
                "created_at": "2026-12-02 11:52:09 UTC+08:00",
                "guardrail_note": "3/4 段完成；第 3 段参考音频 64.20s 超出 60.0s 上限已拦截",
                "playable": False,
                "disabled_reason": "该批次存在失败分片，未合成为完整母带文件，请缩减参考音频后重新提交",
            },
        ]

    def list_takes(self, view: str = "normal") -> list[dict[str, Any]]:
        if view == "empty":
            return []
        return [dict(item) for item in self._takes]

    def get_audio(self, take_id: str) -> bytes | None:
        return self._audio.get(take_id)

    def record_live_take(
        self,
        *,
        text: str,
        ref_count: int,
        wav_bytes: bytes,
        duration_sec: float,
        retried: bool,
        was_trimmed: bool,
        trailing_silence_sec: float,
        guardrail_reason: str,
    ) -> dict[str, Any]:
        self._seq += 1
        now = datetime.now(TZ_BEIJING)
        take_id = f"take_{now.strftime('%Y%m%d')}_{self._seq:02d}"
        trimmed_sec = round(max(0.0, trailing_silence_sec - 0.15), 2) if was_trimmed else 0.0
        note_parts = [f"护栏状态: {guardrail_reason}"]
        if retried:
            note_parts.append("已触发静音自动重试 1 次")
        if was_trimmed:
            note_parts.append(f"已截断尾静音 {trimmed_sec:.2f}s")

        record = {
            "id": take_id,
            "filename": f"live_{take_id}_44k1.wav",
            "text_preview": text[:120] + ("..." if len(text) > 120 else ""),
            "status": "completed",
            "status_label": "护栏已修正" if (retried or was_trimmed) else "已完成",
            "ref_count": ref_count,
            "duration_sec": round(duration_sec, 2),
            "trimmed_silence_sec": trimmed_sec,
            "retried_count": 1 if retried else 0,
            "sample_rate": 44100,
            "created_at": now.strftime("%Y-%m-%d %H:%M:%S UTC+08:00"),
            "guardrail_note": "；".join(note_parts),
            "playable": True,
            "disabled_reason": None,
        }
        self._audio[take_id] = wav_bytes
        self._takes.insert(0, record)
        # Bound in-memory store to latest 30 items
        if len(self._takes) > 30:
            dropped = self._takes.pop()
            self._audio.pop(dropped["id"], None)
        return record


def _load_routing_matrix(configs_dir: Path | None = None) -> list[dict[str, Any]]:
    cfg_root = configs_dir or DEFAULT_CONFIGS_DIR
    rows: list[dict[str, Any]] = []
    for path in sorted((cfg_root / "profiles").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        hw = data.get("hardware", {})
        rows.append(
            {
                "priority": int(data.get("priority", 99)),
                "name": str(data.get("name", path.stem)),
                "backend": str(data.get("backend", "")),
                "model_id": str(data.get("model_id", "")),
                "min_vram_gb": hw.get("min_vram_gb"),
                "max_vram_gb": hw.get("max_vram_gb"),
                "min_sm": hw.get("min_sm"),
                "min_system_ram_gb": hw.get("min_system_ram_gb"),
                "description": str(data.get("description", "")),
            }
        )
    rows.sort(key=lambda r: r["priority"])
    return rows


def build_studio_context(config: ResolvedConfig, tunnel_url: str | None = None) -> dict[str, Any]:
    """Return hardware probe, active config, capabilities, and routing matrix for the Web UI."""
    live_gpus = detect_gpus()
    gpus = live_gpus if live_gpus else config.hardware.gpus
    primary = gpus[0] if gpus else config.hardware.primary_gpu

    is_demo = config.backend == "demo_synth"
    vram_gb = primary.vram_total_gb if primary is not None else 0.0
    sm_ver = primary.sm_version if primary is not None else 0

    can_train_locally = (not is_demo) and primary is not None and vram_gb >= 20.0
    if is_demo:
        train_reason = (
            f"当前运行于中文控制台演示模式（本机探测显存 {vram_gb:.2f} GB），"
            "低于微调最低门槛 20.00 GB（L4 剪枝底座）/ 38.00 GB（A100 35B 全底座），请复制下方命令至云端 GPU 执行。"
        )
    elif primary is None:
        train_reason = "未检测到 NVIDIA GPU，请在 A100 / G4 / L4 节点执行微调。"
    elif vram_gb < 20.0:
        train_reason = (
            f"当前显卡 {primary.name}（{vram_gb:.2f} GB, SM {sm_ver}）显存低于微调最低门槛 20.00 GB，"
            "请在 A100/G4/L4 训练后导出 GGUF 再回到本机部署。"
        )
    else:
        train_reason = ""

    seed_disabled = config.backend == "sglang_omni" or bool(config.engine_args.get("forbid_seed", False))
    seed_reason = (
        "当前 SGLang-Omni 后端禁止透传 seed 参数，网关已自动锁定并剥离以防上游请求被拒绝。"
        if seed_disabled
        else "GGUF / 演示后端允许透传整数 seed（留空表示随机采样）。"
    )

    return {
        "mode": "demo" if is_demo else "live",
        "resolved": {
            "profile_name": config.profile_name,
            "env_name": config.env_name,
            "backend": config.backend,
            "model_id": config.checkpoint_path or config.model_id,
            "gguf_filename": config.gguf_filename,
            "host": config.host,
            "port": config.port,
            "cache_dir": config.cache_dir,
            "venvs_dir": config.venvs_dir,
            "bin_dir": config.bin_dir,
            "log_dir": config.log_dir,
            "tunnel_url": tunnel_url,
            "warnings": config.warnings,
            "session_options": config.session_options,
        },
        "hardware": {
            "gpus": [g.model_dump() for g in gpus],
            "primary_gpu": primary.model_dump() if primary else None,
            "system_ram_total_gb": config.hardware.system_ram_total_gb,
            "system_ram_available_gb": config.hardware.system_ram_available_gb,
            "disk_free_gb": config.hardware.disk_free_gb,
            "platform": config.hardware.platform.model_dump(),
        },
        "capabilities": {
            "can_train_locally": can_train_locally,
            "train_disabled_reason": train_reason,
            "seed_disabled": seed_disabled,
            "seed_disabled_reason": seed_reason,
            "max_reference_audio_seconds": float(config.engine_args.get("max_reference_audio_seconds", 60.0)),
            "max_prompt_rows": int(config.engine_args.get("max_prompt_rows", 8192)),
            "frames_per_second": float(config.engine_args.get("frames_per_second", 21.5332)),
        },
        "routing_matrix": _load_routing_matrix(),
    }
