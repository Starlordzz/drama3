"""SGLang-Omni backend adapter for G4 (96GB) and A100 (80GB / 40GB) deployments."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx

from core.env_manager import IsolatedEnvManager
from core.resolver import ResolvedConfig
from runtime.base import BaseTTSBackend, validate_tts_request
from server.schemas import TTSRequest


class SGLangOmniBackend(BaseTTSBackend):
    """Adapter managing `sgl-omni serve` in `.venvs/sglang` with Drama 3 guardrails."""

    backend_name = "sglang_omni"

    def __init__(self, config: ResolvedConfig) -> None:
        super().__init__(config)
        attn_backend = str(self.config.engine_args.get("attention_backend", "triton")).lower()
        if attn_backend != "triton":
            raise ValueError(
                f"SGLang-Omni Drama 3 requires attention_backend='triton'; got {attn_backend!r} "
                "(fa3 is explicitly unsupported)."
            )
        self._env_mgr = IsolatedEnvManager(config)
        self._proc: subprocess.Popen[str] | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.backend_port}"

    def build_launch_command(self) -> list[str]:
        """Build the upstream `sgl-omni serve` CLI invocation."""
        exe = self._env_mgr.venv_executable("sglang", "sgl-omni")
        cmd = [
            str(exe),
            "serve",
            "--model-path",
            self.effective_model_path(),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.config.backend_port),
            "--tts_engine.engine.attention_backend",
            "triton",
            "--preprocessing.factory.max_reference_audio_seconds",
            str(self.config.engine_args.get("max_reference_audio_seconds", 60.0)),
            "--tts_engine.factory.max_prompt_rows",
            str(self.config.engine_args.get("max_prompt_rows", 8192)),
        ]
        if self.config.gpu_env.tp_size > 1:
            cmd.extend(["--tts_engine.tp_size", str(self.config.gpu_env.tp_size)])
        if self.config.gpu_env.vocoder_gpu is not None:
            cmd.extend(["--vocoder.gpu", str(self.config.gpu_env.vocoder_gpu)])
        return cmd

    def build_outbound_payload(self, request: TTSRequest) -> dict[str, Any]:
        """Construct SGLang-Omni `/v1/tts` payload enforcing seed & top_k=30 guardrails.

        Guardrails:
        1. Validates reference duration <= 60s and prompt rows <= 8192.
        2. Never forwards `seed` (upstream SGLang-Omni refuses requests containing `seed`).
        3. Never injects default `top_k=30` (causes silence after the first phrase).
        """
        validate_tts_request(request, self.config.engine_args)

        payload: dict[str, Any] = {
            "text": request.text,
            "response_format": request.response_format,
            "temperature": (
                request.temperature
                if request.temperature is not None
                else float(self.config.engine_args.get("temperature", 1.0))
            ),
            "top_p": (
                request.top_p
                if request.top_p is not None
                else float(self.config.engine_args.get("top_p", 0.9))
            ),
        }
        if request.references:
            payload["references"] = [
                {
                    "text": ref.text,
                    **({"audio_path": ref.audio_path} if ref.audio_path else {}),
                    **({"audio_base64": ref.audio_base64} if ref.audio_base64 else {}),
                }
                for ref in request.references
            ]
        if request.previous_takes:
            payload["previous_takes"] = list(request.previous_takes)
        if request.max_new_tokens is not None:
            payload["max_new_tokens"] = request.max_new_tokens

        # Only forward top_k if explicitly requested and non-default, never auto-inject top_k=30.
        if request.top_k is not None and not (
            self.config.engine_args.get("omit_default_top_k", True) and request.top_k == 30
        ):
            payload["top_k"] = request.top_k

        # Explicitly guarantee seed is never present in upstream payload.
        payload.pop("seed", None)
        return payload

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
        if self._proc is not None and self._proc.poll() is None:
            return

        log_dir = Path(self.config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        Path(self.config.cache_dir).mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["HF_HOME"] = self.config.cache_dir
        if self.config.gpu_env.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.config.gpu_env.cuda_visible_devices
        if self.config.disable_mmap_on_fuse:
            env["SAFETENSORS_FAST_GPU"] = "0"

        cmd = self.build_launch_command()
        log_file = (log_dir / "sglang_omni.log").open("a", encoding="utf-8")
        self._proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env, text=True)
        await self._wait_until_ready()

    async def _wait_until_ready(self, timeout_sec: float = 180.0) -> None:
        assert self._client is not None
        deadline = asyncio.get_event_loop().time() + timeout_sec
        while asyncio.get_event_loop().time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"sgl-omni exited prematurely with code {self._proc.returncode}. "
                    f"Check logs under {self.config.log_dir}/sglang_omni.log."
                )
            try:
                resp = await self._client.get("/health")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for sgl-omni at {self.base_url}/health.")

    async def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def health_check(self) -> dict[str, Any]:
        running = self._proc is not None and self._proc.poll() is None
        return {
            "backend": self.backend_name,
            "running": running,
            "attention_backend": "triton",
            "model": self.effective_model_path(),
        }

    async def synthesize(self, request: TTSRequest) -> bytes:
        payload = self.build_outbound_payload(request)
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
        # Try /v1/tts first (Fish native), falling back to /v1/audio/speech (OpenAI compat)
        resp = await self._client.post("/v1/tts", json=payload)
        if resp.status_code == 404:
            speech_payload = {
                "input": payload["text"],
                "response_format": payload["response_format"],
                "temperature": payload["temperature"],
                "top_p": payload["top_p"],
                **({"references": payload["references"]} if "references" in payload else {}),
                **({"previous_takes": payload["previous_takes"]} if "previous_takes" in payload else {}),
            }
            resp = await self._client.post("/v1/audio/speech", json=speech_payload)
        resp.raise_for_status()
        return resp.content
