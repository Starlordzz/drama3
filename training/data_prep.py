"""Data preparation: FFmpeg 44.1 kHz EBU R128 transcoding, Silero VAD segmentation, and ASR helpers."""

from __future__ import annotations

import argparse
import array
import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 44100
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
AUDIO_VIDEO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".mp4", ".mkv", ".mov"}


def transcode_and_normalize_ffmpeg(
    input_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    loudnorm_filter: str = LOUDNORM_FILTER,
) -> Path:
    """Convert raw audio/video to mono 44.1 kHz 16-bit PCM WAV with EBU R128 loudness normalization."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("'ffmpeg' binary not found on PATH; required for audio preprocessing.")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-af",
        loudnorm_filter,
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_wav


def _read_wav_pcm16(wav_path: Path) -> tuple[int, array.array]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {wav_path}, got {sw * 8}-bit.")
    pcm = array.array("h")
    pcm.frombytes(raw)
    if ch > 1:
        mono = array.array("h", (int(sum(pcm[i : i + ch]) / ch) for i in range(0, len(pcm), ch)))
        return sr, mono
    return sr, pcm


def _write_wav_pcm16(wav_path: Path, samples: array.array, sample_rate: int = SAMPLE_RATE) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def _merge_and_split_intervals(
    raw_spans: list[tuple[float, float]],
    total_dur: float,
    *,
    min_sec: float = 3.0,
    max_sec: float = 30.0,
    pad_sec: float = 0.2,
) -> list[tuple[float, float]]:
    """Pad speech intervals by 0.1-0.3s, merge close gaps, and clamp to [min_sec, max_sec]."""
    if not raw_spans:
        if total_dur >= min_sec:
            return [(0.0, min(total_dur, max_sec))]
        return []

    padded = [(max(0.0, s - pad_sec), min(total_dur, e + pad_sec)) for s, e in raw_spans]
    merged: list[list[float]] = []
    for s, e in padded:
        if not merged:
            merged.append([s, e])
            continue
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 0.35 and (e - prev_s) <= max_sec:
            merged[-1][1] = max(prev_e, e)
        else:
            merged.append([s, e])

    final_spans: list[tuple[float, float]] = []
    for s, e in merged:
        dur = e - s
        if dur < min_sec:
            continue
        if dur <= max_sec:
            final_spans.append((round(s, 3), round(e, 3)))
        else:
            cur = s
            while cur < e:
                nxt = min(e, cur + max_sec)
                if (nxt - cur) >= min_sec:
                    final_spans.append((round(cur, 3), round(nxt, 3)))
                cur = nxt
    return final_spans


def _silero_vad_timestamps(wav_path: Path) -> list[tuple[float, float]] | None:
    """Detect speech timestamps using Silero VAD when torch + silero-vad are installed."""
    try:
        import numpy as np
        import torch
    except ImportError:
        return None

    sr, mono = _read_wav_pcm16(wav_path)
    audio_f32 = torch.tensor(np.asarray(mono, dtype=np.float32) / 32768.0)
    # Silero VAD expects 16 kHz mono tensor
    if sr != 16000:
        step = max(1, int(round(sr / 16000)))
        audio_16k = audio_f32[::step]
    else:
        audio_16k = audio_f32

    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        model = load_silero_vad()
        stamps = get_speech_timestamps(audio_16k, model, sampling_rate=16000, return_seconds=True)
        return [(float(x["start"]), float(x["end"])) for x in stamps]
    except Exception:
        return None


def _rms_vad_timestamps(
    pcm: array.array,
    sample_rate: int,
    rms_threshold: float = 120.0,
    window_ms: float = 50.0,
) -> list[tuple[float, float]]:
    win_n = max(1, int(sample_rate * window_ms / 1000.0))
    win_sec = win_n / float(sample_rate)
    spans: list[tuple[float, float]] = []
    active_start: float | None = None

    for idx in range(0, len(pcm), win_n):
        chunk = pcm[idx : idx + win_n]
        if not chunk:
            continue
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
        t_start = (idx / win_n) * win_sec
        if rms >= rms_threshold and active_start is None:
            active_start = t_start
        elif rms < rms_threshold and active_start is not None:
            spans.append((active_start, t_start))
            active_start = None
    if active_start is not None:
        spans.append((active_start, len(pcm) / float(sample_rate)))
    return spans


def segment_vad(
    wav_path: Path,
    segments_dir: Path,
    *,
    min_sec: float = 3.0,
    max_sec: float = 30.0,
    pad_sec: float = 0.2,
    use_silero: bool = True,
) -> list[dict[str, Any]]:
    """Split normalized WAV into VAD-bounded segments preserving 0.1-0.3s transition padding."""
    if not (0.1 <= pad_sec <= 0.3):
        pad_sec = max(0.1, min(0.3, pad_sec))
    sr, pcm = _read_wav_pcm16(wav_path)
    total_dur = len(pcm) / float(sr)

    raw_spans = _silero_vad_timestamps(wav_path) if use_silero else None
    if raw_spans is None:
        raw_spans = _rms_vad_timestamps(pcm, sr)

    spans = _merge_and_split_intervals(
        raw_spans, total_dur, min_sec=min_sec, max_sec=max_sec, pad_sec=pad_sec
    )
    segments_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    stem = wav_path.stem

    for idx, (start_s, end_s) in enumerate(spans):
        s_idx = int(start_s * sr)
        e_idx = int(end_s * sr)
        seg_pcm = pcm[s_idx:e_idx]
        if not seg_pcm:
            continue
        out_wav = segments_dir / f"{stem}_{idx:04d}.wav"
        _write_wav_pcm16(out_wav, seg_pcm, sample_rate=sr)
        records.append(
            {
                "id": f"{stem}_{idx:04d}",
                "audio_path": str(out_wav),
                "source_file": str(wav_path),
                "start_sec": start_s,
                "end_sec": end_s,
                "duration_sec": round((e_idx - s_idx) / float(sr), 3),
                "sample_rate": sr,
                "speaker": 0,
                "text": "",
            }
        )
    return records


def _load_external_annotations(input_dir: Path) -> dict[str, dict[str, Any]]:
    """Load verified `.lab` sidecar files and `.jsonl` manifests from `input_dir`."""
    annotations: dict[str, dict[str, Any]] = {}
    for lab in input_dir.rglob("*.lab"):
        text = lab.read_text(encoding="utf-8").strip()
        if text:
            annotations[lab.stem] = {"text": text, "speaker": 0}
    for jpath in input_dir.rglob("*.jsonl"):
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = item.get("id") or (Path(item["audio"]).stem if "audio" in item else None)
            if not key and "audio_path" in item:
                key = Path(item["audio_path"]).stem
            if key:
                annotations[str(key)] = {
                    "text": str(item.get("text", "")),
                    "speaker": int(item.get("speaker", 0)),
                }
    return annotations


def transcribe_with_asr(audio_path: Path, asr_backend: str = "faster-whisper", model_size: str = "medium") -> str:
    """Optional ASR transcription adapter supporting `faster-whisper` and `funasr`."""
    if asr_backend == "faster-whisper":
        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device="auto", compute_type="auto")
        segments, _ = model.transcribe(str(audio_path))
        return " ".join(seg.text.strip() for seg in segments).strip()

    if asr_backend == "funasr":
        from funasr import AutoModel

        model = AutoModel(model="paraformer-zh")
        res = model.generate(input=str(audio_path))
        if isinstance(res, list) and res:
            return str(res[0].get("text", "")).strip()
        return ""

    raise ValueError(f"Unsupported ASR backend: {asr_backend!r}")


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    min_sec: float = 3.0,
    max_sec: float = 30.0,
    pad_sec: float = 0.2,
    use_silero: bool = True,
    asr_backend: str = "none",
) -> Path:
    """Run full audio normalization, VAD slicing, and transcript annotation into `manifest.jsonl`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = output_dir / "normalized"
    seg_dir = output_dir / "segments"
    annotations = _load_external_annotations(input_dir)

    all_records: list[dict[str, Any]] = []
    sources = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_VIDEO_EXTS
    )
    for src in sources:
        norm_wav = norm_dir / f"{src.stem}.wav"
        transcode_and_normalize_ffmpeg(src, norm_wav)
        segs = segment_vad(
            norm_wav,
            seg_dir,
            min_sec=min_sec,
            max_sec=max_sec,
            pad_sec=pad_sec,
            use_silero=use_silero,
        )
        src_ann = annotations.get(src.stem)
        for seg in segs:
            ann = annotations.get(seg["id"]) or src_ann
            if ann:
                seg["text"] = ann["text"]
                seg["speaker"] = ann["speaker"]
            elif asr_backend != "none":
                seg["text"] = transcribe_with_asr(Path(seg["audio_path"]), asr_backend=asr_backend)
            all_records.append(seg)

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return manifest_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare and segment Drama 3 training audio.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-sec", type=float, default=3.0)
    parser.add_argument("--max-sec", type=float, default=30.0)
    parser.add_argument("--pad-sec", type=float, default=0.2)
    parser.add_argument("--asr", default="none", choices=["none", "faster-whisper", "funasr"])
    parser.add_argument("--no-silero", action="store_true")
    args = parser.parse_args(argv)

    manifest = prepare_dataset(
        args.input_dir,
        args.output_dir,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
        pad_sec=args.pad_sec,
        use_silero=not args.no_silero,
        asr_backend=args.asr,
    )
    print(f"Prepared dataset manifest: {manifest}")


if __name__ == "__main__":
    main()
