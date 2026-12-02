"""Unified FastAPI gateway server for Fish Audio Drama 3."""

from __future__ import annotations

import re
import subprocess
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from core.detector import detect_gpus
from core.resolver import ResolvedConfig
from runtime import BaseTTSBackend, InvalidTTSRequestError, create_backend, validate_tts_request
from server.guardrails import inspect_and_guard_wav
from server.schemas import HealthResponse, OpenAISpeechRequest, TTSRequest


def _start_cloudflared_tunnel(config: ResolvedConfig, state: dict[str, Any]) -> None:
    if not config.tunnel.enabled:
        return
    cmd = [
        config.tunnel.bin_path,
        "tunnel",
        "--protocol",
        config.tunnel.protocol,
        "--url",
        f"http://127.0.0.1:{config.port}",
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError:
        return
    state["tunnel_proc"] = proc

    def _watch() -> None:
        if proc.stderr is None:
            return
        for line in proc.stderr:
            match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if match:
                state["tunnel_url"] = match.group(0)
                break

    threading.Thread(target=_watch, daemon=True).start()


def _sanitize_request_for_backend(request: TTSRequest, config: ResolvedConfig) -> TTSRequest:
    """Enforce backend parameter safety rules before calling backend.synthesize()."""
    updates: dict[str, Any] = {}
    if config.backend == "sglang_omni" or config.engine_args.get("forbid_seed", False):
        if request.seed is not None:
            updates["seed"] = None
    if config.engine_args.get("omit_default_top_k", True) and request.top_k == 30:
        updates["top_k"] = None
    return request.model_copy(update=updates) if updates else request


def create_gateway_app(
    config: ResolvedConfig,
    backend: BaseTTSBackend | None = None,
) -> FastAPI:
    """Build the unified FastAPI application exposing `/health`, `/v1/tts`, and `/v1/audio/speech`."""
    active_backend = backend or create_backend(config)
    runtime_state: dict[str, Any] = {"tunnel_proc": None, "tunnel_url": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await active_backend.start()
        _start_cloudflared_tunnel(config, runtime_state)
        try:
            yield
        finally:
            proc = runtime_state.get("tunnel_proc")
            if proc is not None and proc.poll() is None:
                proc.terminate()
            await active_backend.stop()

    app = FastAPI(title="Drama 3 Studio Gateway", version="0.1.0", lifespan=lifespan)
    if config.enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    async def _run_guarded_synthesis(tts_req: TTSRequest) -> Response:
        try:
            validate_tts_request(tts_req, config.engine_args)
        except InvalidTTSRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        safe_req = _sanitize_request_for_backend(tts_req, config)
        raw_wav = await active_backend.synthesize(safe_req)
        guard = inspect_and_guard_wav(raw_wav)

        retried = False
        if guard.needs_retry:
            retried = True
            raw_wav = await active_backend.synthesize(safe_req)
            guard = inspect_and_guard_wav(raw_wav)

        headers = {
            "X-Drama3-Profile": config.profile_name,
            "X-Drama3-Backend": config.backend,
            "X-Drama3-Retried": "true" if retried else "false",
            "X-Drama3-Trimmed": "true" if guard.was_trimmed else "false",
            "X-Drama3-Guardrail": guard.reason,
        }
        media_type = "audio/wav" if safe_req.response_format == "wav" else "audio/pcm"
        return Response(content=guard.wav_bytes, media_type=media_type, headers=headers)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        live_gpus = detect_gpus()
        if not live_gpus and config.hardware.gpus:
            live_gpus = config.hardware.gpus
        vram_status = {
            "gpus": [
                {
                    "index": g.index,
                    "name": g.name,
                    "vram_total_gb": g.vram_total_gb,
                    "vram_free_gb": g.vram_free_gb,
                    "sm_version": g.sm_version,
                }
                for g in live_gpus
            ],
            "system_ram_total_gb": config.hardware.system_ram_total_gb,
            "backend_detail": await active_backend.health_check(),
        }
        return HealthResponse(
            status="ok",
            profile=config.profile_name,
            env=config.env_name,
            backend=config.backend,
            model_path=active_backend.effective_model_path(),
            vram_status=vram_status,
            tunnel_url=runtime_state.get("tunnel_url"),
        )

    @app.post("/v1/tts")
    async def fish_tts(request: TTSRequest) -> Response:
        return await _run_guarded_synthesis(request)

    @app.post("/v1/audio/speech")
    async def openai_speech(request: OpenAISpeechRequest) -> Response:
        tts_req = TTSRequest(
            text=request.input,
            references=request.references,
            previous_takes=request.previous_takes,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            max_new_tokens=request.max_new_tokens,
            seed=request.seed,
            response_format="pcm" if request.response_format == "pcm" else "wav",
        )
        return await _run_guarded_synthesis(tts_req)

    return app
