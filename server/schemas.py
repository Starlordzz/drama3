"""Pydantic request and response schemas for the Drama 3 unified gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ReferenceAudio(BaseModel):
    """Voice cloning reference segment with audio source and transcript."""

    audio_path: str | None = None
    audio_base64: str | None = None
    text: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_audio_source(self) -> ReferenceAudio:
        if not self.audio_path and not self.audio_base64:
            raise ValueError("ReferenceAudio requires either 'audio_path' or 'audio_base64'.")
        return self


class TTSRequest(BaseModel):
    """Fish Audio `/v1/tts` request contract."""

    text: str = Field(..., min_length=1)
    references: list[ReferenceAudio] = Field(default_factory=list)
    previous_takes: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, gt=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=8192)
    seed: int | None = None
    response_format: Literal["wav", "pcm"] = "wav"
    stream: bool = False


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible `/v1/audio/speech` request contract."""

    model: str = "drama-3"
    input: str = Field(..., min_length=1)
    voice: str = "default"
    response_format: Literal["wav", "pcm", "mp3"] = "wav"
    speed: float = Field(default=1.0, gt=0.25, le=4.0)
    references: list[ReferenceAudio] = Field(default_factory=list)
    previous_takes: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, gt=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=8192)
    seed: int | None = None


class HealthResponse(BaseModel):
    """Unified `/health` payload."""

    status: str
    profile: str
    env: str
    backend: str
    model_path: str
    vram_status: dict[str, Any] = Field(default_factory=dict)
    tunnel_url: str | None = None
