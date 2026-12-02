"""Unified FastAPI gateway server package."""

from server.guardrails import GuardrailResult, inspect_and_guard_wav, make_wav_bytes
from server.schemas import HealthResponse, OpenAISpeechRequest, ReferenceAudio, TTSRequest


def __getattr__(name: str):
    if name == "create_gateway_app":
        from server.gateway import create_gateway_app

        return create_gateway_app
    raise AttributeError(f"module 'server' has no attribute {name!r}")


__all__ = [
    "GuardrailResult",
    "HealthResponse",
    "OpenAISpeechRequest",
    "ReferenceAudio",
    "TTSRequest",
    "create_gateway_app",
    "inspect_and_guard_wav",
    "make_wav_bytes",
]
