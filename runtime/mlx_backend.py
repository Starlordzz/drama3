"""Apple Silicon native MLX backend adapter (`mlx-audio>=0.6.2`)."""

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


class MLXAudioBackend(BaseTTSBackend):
    """Adapter managing `mlx_audio.server` in `.venvs/mlx` on Apple Silicon Macs."""

    backend_name = "mlx"

    def __init__(self, config: ResolvedConfig) -> None:
        super().__init__(config)
        self._env_mgr = IsolatedEnvManager(config)
        self._proc: subprocess.Popen[str] | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.backend_port}"

    def build_launch_command(self) -> list[str]:
        py = self._env_mgr.venv_python("mlx")
        return [
            str(py),
            "-m",
            "mlx_audio.server",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.config.backend_port),
        ]

    def build_outbound_payload(self, request: TTSRequest) -> dict[str, Any]:
        validate_tts_request(request, self.config.engine_args)
        payload: dict[str, Any] = {
            "model": self.effective_model_path(),
            "input": request.text,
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
        if request.max_new_tokens is not None:
            payload["max_tokens"] = request.max_new_tokens
        if request.references:
            payload["ref_audio"] = [
                ref.audio_base64 or ref.audio_path for ref in request.references
            ]
            payload["ref_text"] = [ref.text for ref in request.references]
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
        log_file = (log_dir / "mlx_audio.log").open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            self.build_launch_command(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
        )
        await self._wait_until_ready()

    async def _wait_until_ready(self, timeout_sec: float = 120.0) -> None:
        assert self._client is not None
        deadline = asyncio.get_event_loop().time() + timeout_sec
        while asyncio.get_event_loop().time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(f"mlx_audio.server exited with code {self._proc.returncode}.")
            try:
                resp = await self._client.get("/v1/models")
                if resp.status_code in (200, 404):
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for mlx_audio.server at {self.base_url}.")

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
        return {
            "backend": self.backend_name,
            "running": self._proc is not None and self._proc.poll() is None,
            "model": self.effective_model_path(),
        }

    async def synthesize(self, request: TTSRequest) -> bytes:
        payload = self.build_outbound_payload(request)
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
        resp = await self._client.post("/v1/audio/speech", json=payload)
        resp.raise_for_status()
        return resp.content
