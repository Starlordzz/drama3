"""Runtime backend factory and exports."""

from __future__ import annotations

from core.resolver import ResolvedConfig
from runtime.base import BaseTTSBackend, InvalidTTSRequestError, validate_tts_request
from runtime.demo_backend import DemoTTSBackend
from runtime.ggml_backend import AudioCppGGUFBackend
from runtime.mlx_backend import MLXAudioBackend
from runtime.sglang_backend import SGLangOmniBackend


def create_backend(config: ResolvedConfig) -> BaseTTSBackend:
    """Instantiate the concrete backend matching `config.backend`."""
    mapping: dict[str, type[BaseTTSBackend]] = {
        "sglang_omni": SGLangOmniBackend,
        "audio_cpp_gguf": AudioCppGGUFBackend,
        "mlx": MLXAudioBackend,
        "demo_synth": DemoTTSBackend,
    }
    cls = mapping.get(config.backend)
    if cls is None:
        raise ValueError(f"Unknown backend {config.backend!r}.")
    return cls(config)


__all__ = [
    "AudioCppGGUFBackend",
    "BaseTTSBackend",
    "DemoTTSBackend",
    "InvalidTTSRequestError",
    "MLXAudioBackend",
    "SGLangOmniBackend",
    "create_backend",
    "validate_tts_request",
]
