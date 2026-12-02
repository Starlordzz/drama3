"""Zero-torch local demo TTS backend for instant Chinese Web Studio evaluation."""

from __future__ import annotations

import math
import re
from typing import Any

from core.resolver import ResolvedConfig
from runtime.base import BaseTTSBackend, validate_tts_request
from server.guardrails import make_wav_bytes
from server.schemas import TTSRequest

SAMPLE_RATE = 44100
SPEAKER_SEGMENT_RE = re.compile(r"<\|speaker:(\d+)\|>")
INLINE_TAG_RE = re.compile(r"\[[^\]]+\]|<[^>]+>")


def synthesize_demo_speech_wav(
    text: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    base_duration_min_sec: float = 1.4,
    base_duration_max_sec: float = 8.0,
) -> bytes:
    """Generate pleasant multi-speaker harmonic cadence 44.1 kHz PCM WAV without torch."""
    # Split into speaker turns to modulate pitch per speaker tag
    tokens = SPEAKER_SEGMENT_RE.split(text)
    segments: list[tuple[int, str]] = []
    if len(tokens) == 1:
        segments.append((0, tokens[0]))
    else:
        lead = tokens[0].strip()
        if lead:
            segments.append((0, lead))
        for idx in range(1, len(tokens), 2):
            spk_id = int(tokens[idx])
            seg_text = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            if seg_text.strip():
                segments.append((spk_id, seg_text))
    if not segments:
        segments = [(0, text)]

    all_samples: list[int] = []
    total_chars = sum(max(1, len(INLINE_TAG_RE.sub("", s).strip())) for _, s in segments)
    target_total_sec = min(base_duration_max_sec, max(base_duration_min_sec, total_chars * 0.14))

    for seg_idx, (spk_id, raw_seg) in enumerate(segments):
        clean_seg = INLINE_TAG_RE.sub("", raw_seg).strip()
        seg_ratio = max(1, len(clean_seg)) / float(max(1, total_chars))
        seg_sec = max(0.55, target_total_sec * seg_ratio)
        n_samples = int(seg_sec * sample_rate)

        # Distinct warm fundamental frequency per speaker (male/female/alt ranges)
        base_f0 = 135.0 + (spk_id % 6) * 38.0
        syllable_hz = 4.2 + (spk_id % 3) * 0.6

        for i in range(n_samples):
            t = i / float(sample_rate)
            # Smooth attack & release fade over 35 ms
            fade_in = min(1.0, i / (sample_rate * 0.035))
            fade_out = min(1.0, (n_samples - 1 - i) / (sample_rate * 0.045))
            # Syllable amplitude cadence envelope
            cadence = 0.45 + 0.55 * abs(math.sin(math.pi * syllable_hz * t))
            # Subtle pitch contour variation
            f0 = base_f0 * (1.0 + 0.07 * math.sin(2.0 * math.pi * 1.4 * t + seg_idx))
            tone = (
                0.55 * math.sin(2.0 * math.pi * f0 * t)
                + 0.28 * math.sin(2.0 * math.pi * (2.0 * f0) * t)
                + 0.14 * math.sin(2.0 * math.pi * (3.0 * f0) * t)
            )
            amp = int(7200 * fade_in * fade_out * cadence * tone)
            all_samples.append(max(-32767, min(32767, amp)))

        # Brief natural pause (120 ms) between speaker turns
        if seg_idx < len(segments) - 1:
            all_samples.extend([0] * int(sample_rate * 0.12))

    return make_wav_bytes(all_samples, sample_rate=sample_rate, channels=1)


class DemoTTSBackend(BaseTTSBackend):
    """Lightweight demo synthesis backend enforcing all Drama 3 request guardrails."""

    backend_name = "demo_synth"

    def __init__(self, config: ResolvedConfig) -> None:
        super().__init__(config)
        self._running = False

    async def start(self) -> None:
        self._running = True

    async def stop(self) -> None:
        self._running = False

    async def health_check(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "running": self._running,
            "mode": "demo",
            "note": "Zero-torch local demo synthesizer active; switch to A100/L4/T4/8G+32G for real weights.",
        }

    async def synthesize(self, request: TTSRequest) -> bytes:
        validate_tts_request(request, self.config.engine_args)
        return synthesize_demo_speech_wav(request.text)
