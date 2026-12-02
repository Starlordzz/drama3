"""Audio output guardrails: leading/all silence detection, tail trimming, and retry trigger."""

from __future__ import annotations

import array
import io
import math
import wave
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class GuardrailResult:
    """Inspection and post-processing result for synthesized WAV audio."""

    wav_bytes: bytes
    sample_rate: int
    duration_sec: float
    is_all_silent: bool
    has_excessive_leading_silence: bool
    trailing_silence_sec: float
    was_trimmed: bool
    needs_retry: bool
    reason: str = "ok"


def make_wav_bytes(samples: Sequence[int], sample_rate: int = 44100, channels: int = 1) -> bytes:
    """Encode 16-bit signed integer PCM samples into WAV bytes using stdlib wave."""
    buf = io.BytesIO()
    arr = array.array("h", samples)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def _decode_pcm16_wav(wav_bytes: bytes) -> tuple[int, int, array.array]:
    """Decode WAV bytes into (sample_rate, channels, mono int16 array)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit PCM).")

    pcm = array.array("h")
    pcm.frombytes(raw_frames)
    if channels == 1:
        return sample_rate, channels, pcm

    # Mix multi-channel PCM down to mono for silence inspection
    mono = array.array("h")
    for idx in range(0, len(pcm), channels):
        frame = pcm[idx : idx + channels]
        mono.append(int(sum(frame) / len(frame)))
    return sample_rate, channels, mono


def _window_rms_values(samples: array.array, window_size: int) -> list[float]:
    if not samples:
        return []
    rms_list: list[float] = []
    for start in range(0, len(samples), window_size):
        chunk = samples[start : start + window_size]
        if not chunk:
            continue
        sq_sum = sum(s * s for s in chunk)
        rms_list.append(math.sqrt(sq_sum / len(chunk)))
    return rms_list


def inspect_and_guard_wav(
    wav_bytes: bytes,
    *,
    max_leading_silence_sec: float = 3.0,
    max_trailing_silence_sec: float = 1.5,
    keep_tail_sec: float = 0.15,
    silence_rms_threshold: float = 80.0,
    window_ms: float = 50.0,
) -> GuardrailResult:
    """Inspect a 44.1 kHz WAV payload for silent failures and abnormal trailing silence."""
    try:
        sample_rate, channels, mono = _decode_pcm16_wav(wav_bytes)
    except (wave.Error, EOFError, ValueError):
        return GuardrailResult(
            wav_bytes=wav_bytes,
            sample_rate=44100,
            duration_sec=0.0,
            is_all_silent=True,
            has_excessive_leading_silence=False,
            trailing_silence_sec=0.0,
            was_trimmed=False,
            needs_retry=True,
            reason="invalid_or_empty_wav",
        )

    total_samples = len(mono)
    duration_sec = round(total_samples / float(sample_rate), 4) if sample_rate > 0 else 0.0
    if total_samples == 0:
        return GuardrailResult(
            wav_bytes=wav_bytes,
            sample_rate=sample_rate,
            duration_sec=0.0,
            is_all_silent=True,
            has_excessive_leading_silence=False,
            trailing_silence_sec=0.0,
            was_trimmed=False,
            needs_retry=True,
            reason="empty_audio",
        )

    win_samples = max(1, int(sample_rate * (window_ms / 1000.0)))
    rms_windows = _window_rms_values(mono, win_samples)
    active_indices = [i for i, rms in enumerate(rms_windows) if rms >= silence_rms_threshold]

    if not active_indices:
        return GuardrailResult(
            wav_bytes=wav_bytes,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            is_all_silent=True,
            has_excessive_leading_silence=False,
            trailing_silence_sec=duration_sec,
            was_trimmed=False,
            needs_retry=True,
            reason="all_silent_output",
        )

    first_active = active_indices[0]
    last_active = active_indices[-1]
    win_sec = win_samples / float(sample_rate)
    leading_silence_sec = round(first_active * win_sec, 4)
    trailing_windows = len(rms_windows) - 1 - last_active
    trailing_silence_sec = round(trailing_windows * win_sec, 4)

    if leading_silence_sec > max_leading_silence_sec:
        return GuardrailResult(
            wav_bytes=wav_bytes,
            sample_rate=sample_rate,
            duration_sec=duration_sec,
            is_all_silent=False,
            has_excessive_leading_silence=True,
            trailing_silence_sec=trailing_silence_sec,
            was_trimmed=False,
            needs_retry=True,
            reason="excessive_leading_silence",
        )

    out_bytes = wav_bytes
    was_trimmed = False
    if trailing_silence_sec > max_trailing_silence_sec:
        # Preserve original channels when trimming trailing silence
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        orig_pcm = array.array("h")
        orig_pcm.frombytes(raw)
        keep_mono_samples = min(
            total_samples,
            (last_active + 1) * win_samples + int(keep_tail_sec * sample_rate),
        )
        trimmed_pcm = orig_pcm[: keep_mono_samples * channels]
        out_bytes = make_wav_bytes(trimmed_pcm, sample_rate=sample_rate, channels=channels)
        duration_sec = round(keep_mono_samples / float(sample_rate), 4)
        was_trimmed = True

    return GuardrailResult(
        wav_bytes=out_bytes,
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        is_all_silent=False,
        has_excessive_leading_silence=False,
        trailing_silence_sec=trailing_silence_sec,
        was_trimmed=was_trimmed,
        needs_retry=False,
        reason="trimmed_trailing_silence" if was_trimmed else "ok",
    )
