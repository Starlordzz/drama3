"""Abstract base class and shared request guardrails for Drama 3 inference backends."""

from __future__ import annotations

import base64
import io
import math
import re
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from core.resolver import ResolvedConfig
from server.schemas import ReferenceAudio, TTSRequest

FRAMES_PER_SECOND = 44100.0 / 2048.0  # 21.533203125 frames/s
SPEAKER_TAG_RE = re.compile(r"<\|speaker:(\d+)\|>")
FORBIDDEN_STRUCTURAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
)


class InvalidTTSRequestError(ValueError):
    """Raised when a TTS request violates model or backend limits (maps to HTTP 400)."""


def measure_reference_duration_seconds(ref: ReferenceAudio) -> float | None:
    """Measure WAV duration in seconds from base64 payload or local file path."""
    raw_bytes: bytes | None = None
    if ref.audio_base64:
        b64_payload = ref.audio_base64.split(",", 1)[-1]
        try:
            raw_bytes = base64.b64decode(b64_payload, validate=True)
        except Exception as exc:
            raise InvalidTTSRequestError(f"Invalid audio_base64 payload: {exc}") from exc
    elif ref.audio_path:
        path = Path(ref.audio_path)
        if path.is_file() and path.suffix.lower() == ".wav":
            raw_bytes = path.read_bytes()

    if raw_bytes is None:
        return None

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                raise InvalidTTSRequestError("Reference WAV has invalid sample rate <= 0.")
            return frames / float(rate)
    except wave.Error:
        return None


def validate_drama3_text_syntax(text: str, field_name: str = "text") -> None:
    """Enforce Drama 3 speaker tag range (0..15) and forbid internal structural markers."""
    if not text.strip():
        raise InvalidTTSRequestError(f"{field_name} must not be empty.")
    for tok in FORBIDDEN_STRUCTURAL_TOKENS:
        if tok in text:
            raise InvalidTTSRequestError(f"{field_name} must not contain internal token {tok!r}.")
    for match in re.finditer(r"<\|speaker", text):
        full = SPEAKER_TAG_RE.match(text, match.start())
        if not full or int(full.group(1)) > 15:
            raise InvalidTTSRequestError(
                f"{field_name} contains invalid speaker tag; valid range is <|speaker:0|> to <|speaker:15|>."
            )


def estimate_prompt_rows(
    request: TTSRequest,
    ref_durations: list[float],
    frames_per_second: float = FRAMES_PER_SECOND,
) -> int:
    """Estimate Drama 3 prompt row count (text tokens + ~21.53 frames/s of reference audio)."""
    # Conservative token estimate (~1 token per 2 UTF-8 bytes + ChatML framing overhead)
    text_rows = max(16, math.ceil(len(request.text.encode("utf-8")) * 0.75) + 32)
    for ref in request.references:
        text_rows += max(8, math.ceil(len(ref.text.encode("utf-8")) * 0.75) + 16)
    for prev in request.previous_takes:
        text_rows += max(16, math.ceil(len(prev.encode("utf-8")) * 0.75) + 24)
    audio_rows = sum(math.ceil(dur * frames_per_second) for dur in ref_durations)
    return text_rows + audio_rows


def validate_tts_request(request: TTSRequest, engine_args: dict[str, Any]) -> None:
    """Pre-flight validation for Drama 3 reference audio limits and prompt row budget."""
    validate_drama3_text_syntax(request.text, "text")
    max_refs = engine_args.get("max_references")
    if max_refs is not None and len(request.references) > int(max_refs):
        raise InvalidTTSRequestError(
            f"Too many reference clips ({len(request.references)} > max {int(max_refs)})."
        )

    max_ref_sec = float(engine_args.get("max_reference_audio_seconds", 60.0))
    max_prompt_rows = int(engine_args.get("max_prompt_rows", 8192))
    fps = float(engine_args.get("frames_per_second", FRAMES_PER_SECOND))

    ref_durations: list[float] = []
    for idx, ref in enumerate(request.references, 1):
        validate_drama3_text_syntax(ref.text, f"references[{idx - 1}].text")
        dur = measure_reference_duration_seconds(ref)
        if dur is not None:
            if dur > max_ref_sec:
                raise InvalidTTSRequestError(
                    f"Reference {idx} duration {dur:.2f}s exceeds limit {max_ref_sec:.1f}s."
                )
            ref_durations.append(dur)

    est_rows = estimate_prompt_rows(request, ref_durations, frames_per_second=fps)
    if est_rows > max_prompt_rows:
        raise InvalidTTSRequestError(
            f"Estimated prompt rows ({est_rows}) exceed max_prompt_rows ({max_prompt_rows}) "
            f"at {fps:.2f} frames/s."
        )


class BaseTTSBackend(ABC):
    """Unified runtime interface implemented by SGLang-Omni, audio.cpp GGUF, and MLX backends."""

    backend_name: str = "base"

    def __init__(self, config: ResolvedConfig) -> None:
        self.config = config

    def effective_model_path(self) -> str:
        if self.config.checkpoint_path:
            return self.config.checkpoint_path
        return self.config.model_id

    @abstractmethod
    async def start(self) -> None:
        """Start underlying inference subprocess or prepare weights."""

    @abstractmethod
    async def stop(self) -> None:
        """Gracefully terminate underlying inference subprocess."""

    @abstractmethod
    async def health_check(self) -> dict[str, Any]:
        """Return backend readiness and process status."""

    @abstractmethod
    async def synthesize(self, request: TTSRequest) -> bytes:
        """Synthesize 44.1 kHz WAV audio bytes for a validated TTSRequest."""
