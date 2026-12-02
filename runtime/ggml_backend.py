"""audio.cpp / GGML backend adapter for L4 (24GB), T4 (16GB), and 8GB offload profiles."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx
from huggingface_hub import hf_hub_download

from core.env_manager import IsolatedEnvManager
from core.resolver import ResolvedConfig
from runtime.base import BaseTTSBackend, validate_tts_request
from server.schemas import TTSRequest


class AudioCppGGUFBackend(BaseTTSBackend):
    """Adapter managing `audiocpp_server` with CPU expert offloading & GGUF caching."""

    backend_name = "audio_cpp_gguf"

    def __init__(self, config: ResolvedConfig) -> None:
        super().__init__(config)
        self._env_mgr = IsolatedEnvManager(config)
        self._proc: subprocess.Popen[str] | None = None
        self._client: httpx.AsyncClient | None = None
        self._resolved_gguf_path: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.backend_port}"

    def resolve_weights(self) -> Path:
        """Resolve local `--checkpoint` GGUF or download the profile GGUF + codec from HF Hub."""
        if self.config.checkpoint_path:
            ckpt = Path(self.config.checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(f"GGUF checkpoint not found: {ckpt}")
            self._resolved_gguf_path = ckpt
            return ckpt

        cache_dir = Path(self.config.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        filename = self.config.gguf_filename
        if not filename:
            raise ValueError(f"Profile '{self.config.profile_name}' has no gguf_filename configured.")

        gguf_local = hf_hub_download(
            repo_id=self.config.model_id,
            filename=filename,
            cache_dir=str(cache_dir),
        )
        if self.config.codec_repo:
            # Ensure standalone codec weights are cached if needed by companion converters/tools.
            try:
                hf_hub_download(
                    repo_id=self.config.codec_repo,
                    filename="codec.pth",
                    cache_dir=str(cache_dir),
                )
            except Exception:
                pass

        self._resolved_gguf_path = Path(gguf_local)
        return self._resolved_gguf_path

    def build_server_config(self, gguf_path: str | Path) -> dict[str, Any]:
        """Assemble `drama3-server.json` including GPU/CPU MoE offload session options."""
        has_gpu = self.config.hardware.primary_gpu is not None
        session_opts = dict(self.config.session_options)
        # Guarantee critical defaults for 24GB/16GB/8GB memory budgets
        session_opts.setdefault("moe_cpu_expert_layers", 40 if self.config.profile_name == "gpu_8g_offload" else 0)
        session_opts.setdefault("fish_drama3.codec_encoder_chunk_samples", 131072)
        session_opts.setdefault("fish_drama3.codec_backend", "same")

        return {
            "host": "127.0.0.1",
            "port": self.config.backend_port,
            "backend": "cuda" if has_gpu else "cpu",
            "threads": min(8, os.cpu_count() or 4),
            "lazy_load": False,
            "max_loaded_models": 1,
            "ui": False,
            "models": [
                {
                    "id": "drama-3",
                    "family": "fish_drama3",
                    "path": str(gguf_path),
                    "task": "tts",
                    "mode": "offline",
                    "session_options": session_opts,
                    "default_request_options": {"max_tokens": 1024},
                }
            ],
        }

    def build_outbound_payload(self, request: TTSRequest, temp_dir: Path | None = None) -> dict[str, Any]:
        """Build `audiocpp_server` `/v1/audio/speech` request JSON."""
        validate_tts_request(request, self.config.engine_args)
        payload: dict[str, Any] = {
            "model": "drama-3",
            "input": request.text,
            "response_format": request.response_format,
            "temperature": (
                request.temperature
                if request.temperature is not None
                else float(self.config.engine_args.get("temperature", 0.7))
            ),
            "top_p": (
                request.top_p
                if request.top_p is not None
                else float(self.config.engine_args.get("top_p", 0.7))
            ),
        }
        if request.top_k is not None:
            payload["top_k"] = request.top_k
        if request.max_new_tokens is not None:
            payload["max_tokens"] = request.max_new_tokens
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.previous_takes:
            payload["previous_takes"] = list(request.previous_takes)

        if request.references:
            refs_out: list[dict[str, str]] = []
            for idx, ref in enumerate(request.references):
                audio_path = ref.audio_path
                if not audio_path and ref.audio_base64 and temp_dir is not None:
                    raw_b64 = ref.audio_base64.split(",", 1)[-1]
                    wav_dest = temp_dir / f"ref_{idx}.wav"
                    wav_dest.write_bytes(base64.b64decode(raw_b64))
                    audio_path = str(wav_dest)
                refs_out.append(
                    {
                        "text": ref.text,
                        **({"audio_path": audio_path} if audio_path else {}),
                    }
                )
            payload["references"] = refs_out
        return payload

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
        if self._proc is not None and self._proc.poll() is None:
            return

        gguf_path = self.resolve_weights()
        server_bin = self._env_mgr.audiocpp_binary("audiocpp_server")
        if not server_bin.exists():
            raise FileNotFoundError(
                f"audiocpp_server binary not found at {server_bin}. Run 'python cli.py setup' first."
            )

        log_dir = Path(self.config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = Path(self.config.cache_dir) / f"drama3-server-{self.config.profile_name}.json"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(self.build_server_config(gguf_path), indent=2), encoding="utf-8")

        env = os.environ.copy()
        if self.config.gpu_env.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.config.gpu_env.cuda_visible_devices

        log_file = (log_dir / "audiocpp_server.log").open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            [str(server_bin), "--config", str(cfg_path)],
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
                raise RuntimeError(
                    f"audiocpp_server exited prematurely with code {self._proc.returncode}."
                )
            try:
                resp = await self._client.get("/health")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for audiocpp_server at {self.base_url}/health.")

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
            "gguf_path": str(self._resolved_gguf_path or self.effective_model_path()),
            "session_options": self.config.session_options,
            "gpu_resident": self.config.gpu_resident_components,
            "cpu_offload": self.config.cpu_offload_components,
        }

    async def synthesize(self, request: TTSRequest) -> bytes:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
        with tempfile.TemporaryDirectory(prefix="drama3_ggml_ref_") as tmp:
            payload = self.build_outbound_payload(request, temp_dir=Path(tmp))
            resp = await self._client.post("/v1/audio/speech", json=payload)
            resp.raise_for_status()
            return resp.content
