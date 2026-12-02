"""Unit tests for FastAPI gateway endpoints, SGLang guardrails, and silent-audio retry."""

from __future__ import annotations

import base64
import math
from typing import Any

import pytest
from fastapi.testclient import TestClient

from core.detector import GPUDevice, HardwareReport, PlatformInfo
from core.resolver import ResolvedConfig, resolve_runtime_config
from runtime.base import BaseTTSBackend
from runtime.demo_backend import DemoTTSBackend
from runtime.sglang_backend import SGLangOmniBackend
from server.gateway import create_gateway_app
from server.guardrails import inspect_and_guard_wav, make_wav_bytes
from server.schemas import ReferenceAudio, TTSRequest


def _make_sine_wav(duration_sec: float, amplitude: int = 8000, sample_rate: int = 44100) -> bytes:
    n_samples = int(duration_sec * sample_rate)
    samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_samples)]
    return make_wav_bytes(samples, sample_rate=sample_rate)


def _make_silent_wav(duration_sec: float, sample_rate: int = 44100) -> bytes:
    return make_wav_bytes([0] * int(duration_sec * sample_rate), sample_rate=sample_rate)


def _a100_config():
    gpu = GPUDevice(
        index=0,
        name="NVIDIA A100-SXM4-80GB",
        vram_total_gb=80.0,
        vram_free_gb=78.0,
        compute_capability="8.0",
        sm_version=80,
    )
    plat = PlatformInfo(os_type="linux", arch="x86_64")
    report = HardwareReport(
        gpus=[gpu],
        primary_gpu=gpu,
        system_ram_total_gb=128.0,
        system_ram_available_gb=110.0,
        disk_free_gb=500.0,
        platform=plat,
        environment_guess="linux_server",
    )
    return resolve_runtime_config(report)


class MockTTSBackend(BaseTTSBackend):
    backend_name = "mock_sglang_omni"

    def __init__(self, config, outputs: list[bytes]) -> None:
        super().__init__(config)
        self._outputs = list(outputs)
        self.received_requests: list[TTSRequest] = []
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def health_check(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "running": self.started}

    async def synthesize(self, request: TTSRequest) -> bytes:
        self.received_requests.append(request)
        if len(self._outputs) > 1:
            return self._outputs.pop(0)
        return self._outputs[0]


def test_sglang_backend_guardrails_reject_fa3_and_strip_seed_and_topk30() -> None:
    cfg = _a100_config()
    bad_cfg = cfg.model_copy(update={"engine_args": {**cfg.engine_args, "attention_backend": "fa3"}})
    with pytest.raises(ValueError, match="triton"):
        SGLangOmniBackend(bad_cfg)

    backend = SGLangOmniBackend(cfg)
    cmd = backend.build_launch_command()
    assert "--tts_engine.engine.attention_backend" in cmd
    assert "triton" in cmd
    assert "fa3" not in cmd

    req = TTSRequest(text="[sighs] Hello there.", seed=999, top_k=None)
    payload = backend.build_outbound_payload(req)
    assert "seed" not in payload
    assert "top_k" not in payload

    req_topk30 = TTSRequest(text="Hello", top_k=30)
    payload2 = backend.build_outbound_payload(req_topk30)
    assert "top_k" not in payload2


def test_gateway_health_tts_and_openai_speech_strip_seed() -> None:
    cfg = _a100_config()
    good_wav = _make_sine_wav(0.5)
    ref_wav_b64 = base64.b64encode(_make_sine_wav(2.0)).decode("ascii")
    mock = MockTTSBackend(cfg, [good_wav])
    app = create_gateway_app(cfg, backend=mock)

    with TestClient(app) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "ok"
        assert h_data["profile"] == "g4_a100_80g_fp8"
        assert h_data["backend"] == "sglang_omni"

        tts_resp = client.post(
            "/v1/tts",
            json={
                "text": "<|speaker:0|> [sighs] Let us go. [laughs]",
                "references": [{"audio_base64": ref_wav_b64, "text": "Reference text."}],
                "seed": 42,
            },
        )
        assert tts_resp.status_code == 200
        assert tts_resp.headers["content-type"] == "audio/wav"
        assert tts_resp.headers["x-drama3-retried"] == "false"
        assert mock.received_requests[-1].seed is None
        assert mock.received_requests[-1].top_k is None

        oai_resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "drama-3",
                "input": "<|speaker:1|> Copy that.",
                "seed": 77,
            },
        )
        assert oai_resp.status_code == 200
        assert mock.received_requests[-1].seed is None


def test_gateway_rejects_reference_audio_over_60_seconds() -> None:
    cfg = _a100_config()
    mock = MockTTSBackend(cfg, [_make_sine_wav(0.3)])
    app = create_gateway_app(cfg, backend=mock)

    long_ref_b64 = base64.b64encode(_make_sine_wav(61.5, sample_rate=8000)).decode("ascii")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/tts",
            json={
                "text": "Hello",
                "references": [{"audio_base64": long_ref_b64, "text": "Long clip"}],
            },
        )
        assert resp.status_code == 400
        assert "60.0s" in resp.json()["detail"]
        assert len(mock.received_requests) == 0


def test_gateway_retries_once_on_all_silent_wav_and_trims_trailing_silence() -> None:
    cfg = _a100_config()
    silent_wav = _make_silent_wav(1.0)
    voiced_plus_long_tail = make_wav_bytes(
        [int(8000 * math.sin(2.0 * math.pi * 440.0 * i / 44100)) for i in range(44100 // 2)]
        + [0] * (44100 * 3),
        sample_rate=44100,
    )
    mock = MockTTSBackend(cfg, [silent_wav, voiced_plus_long_tail])
    app = create_gateway_app(cfg, backend=mock)

    with TestClient(app) as client:
        resp = client.post("/v1/tts", json={"text": "Retry test"})
        assert resp.status_code == 200
        assert len(mock.received_requests) == 2
        assert resp.headers["x-drama3-retried"] == "true"
        assert resp.headers["x-drama3-trimmed"] == "true"

        checked = inspect_and_guard_wav(resp.content)
        assert checked.is_all_silent is False
        assert checked.duration_sec < 1.0


def test_chinese_web_studio_ui_states_and_demo_backend() -> None:
    gpu = GPUDevice(
        index=0,
        name="NVIDIA GeForce RTX 3060 Laptop GPU",
        vram_total_gb=6.0,
        vram_free_gb=4.5,
        compute_capability="8.6",
        sm_version=86,
    )
    plat = PlatformInfo(os_type="linux", arch="x86_64", is_wsl2=True)
    report = HardwareReport(
        gpus=[gpu],
        primary_gpu=gpu,
        system_ram_total_gb=11.37,
        system_ram_available_gb=8.0,
        disk_free_gb=50.0,
        platform=plat,
        environment_guess="local_pc",
    )
    demo_cfg = ResolvedConfig(
        profile_name="demo_preview",
        env_name="local_pc",
        backend="demo_synth",
        model_id="fishaudio/drama-3 (演示合成器)",
        hardware=report,
        engine_args={
            "max_reference_audio_seconds": 60.0,
            "max_prompt_rows": 8192,
            "frames_per_second": 21.5332,
        },
    )
    app = create_gateway_app(demo_cfg, backend=DemoTTSBackend(demo_cfg))

    with TestClient(app) as client:
        # 1. Chinese Web Studio HTML & static stylesheet served cleanly
        page = client.get("/")
        assert page.status_code == 200
        assert "Drama 3 Studio · 中文语音导播台" in page.text
        assert "/static/styles.css" in page.text
        css = client.get("/static/styles.css")
        assert css.status_code == 200
        assert "--shadow-popover" in css.text

        # 2. Context reports demo mode & disabled local training reason for 6GB GPU
        ctx = client.get("/api/studio/context").json()
        assert ctx["mode"] == "demo"
        assert ctx["capabilities"]["can_train_locally"] is False
        assert "20.00 GB" in ctx["capabilities"]["train_disabled_reason"]
        assert len(ctx["routing_matrix"]) == 6

        # 3. Takes cover 5 business edge cases + empty + error states
        takes = client.get("/api/studio/takes").json()["takes"]
        statuses = {t["status"] for t in takes}
        assert {"in_progress", "completed", "partial_failed"}.issubset(statuses)
        assert any("UTC+00:00" in t["created_at"] for t in takes)
        assert any(t["trimmed_silence_sec"] == 4.82 and t["retried_count"] == 1 for t in takes)
        assert client.get("/api/studio/takes?view=empty").json()["takes"] == []
        assert client.get("/api/studio/takes?view=error").status_code == 503

        # 4. DemoTTSBackend synthesizes valid WAV and appends live take
        synth = client.post(
            "/v1/tts",
            json={"text": "<|speaker:0|> [sighs] 测试中文语音合成。 <|speaker:1|> 收到。"},
        )
        assert synth.status_code == 200
        assert synth.headers["content-type"] == "audio/wav"
        checked = inspect_and_guard_wav(synth.content)
        assert checked.is_all_silent is False
        assert checked.sample_rate == 44100

        updated_takes = client.get("/api/studio/takes").json()["takes"]
        assert len(updated_takes) == len(takes) + 1
        live_id = updated_takes[0]["id"]
        audio_resp = client.get(f"/api/studio/takes/{live_id}/audio")
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 44
