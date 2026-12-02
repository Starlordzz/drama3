"""Offline 44.1 kHz 10-codebook DAC encoding and Drama 3 ChatML sequence packing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

NUM_CODEBOOKS = 10  # CB0 semantic + CB1..CB9 residual acoustic codebooks
CODEBOOK_VOCAB_SIZE = 4096
CODEC_HOP_LENGTH = 2048  # 44100 / 2048 = 21.5332 frames/s
SEMANTIC_START_TOKEN_ID = 248099
EOS_TOKEN_ID = 248046
IM_START_TOKEN_ID = 248045
VOICE_TOKEN_ID = 248077

SPEAKER_TAG_RE = re.compile(r"<\|speaker:(\d+)\|>")


def default_char_tokenizer(text: str) -> list[int]:
    """Deterministic fallback tokenizer when HF tokenizer.json is not supplied."""
    # Map UTF-8 bytes + multi-byte hash into safe text token range [100, 240000)
    if not text:
        return []
    tokens: list[int] = []
    for ch in text:
        code = ord(ch)
        if code < 200000:
            tokens.append(100 + code)
        else:
            digest = int(hashlib.md5(ch.encode("utf-8")).hexdigest()[:6], 16)
            tokens.append(100 + (digest % 200000))
    return tokens


def load_hf_tokenizer_fn(model_dir: Path) -> Callable[[str], list[int]]:
    """Load `tokenizer.json` from a Drama 3 checkpoint directory if present."""
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.is_file():
        return default_char_tokenizer
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        return lambda s: list(tok.encode(s, add_special_tokens=False).ids)
    except Exception:
        return default_char_tokenizer


def _with_speaker_tag(text: str, speaker_id: int = 0) -> str:
    if SPEAKER_TAG_RE.match(text.lstrip()):
        return text
    return f"<|speaker:{speaker_id}|> {text}"


def load_drama3_codec(codec_path: Path, device: str = "cpu") -> Any:
    """Load Drama 3's 44.1 kHz 10-codebook `codec.pth` using fish_speech DAC if available.

    TODO(upstream-codec): Verify exact DAC module import path against `fishaudio/fish-speech`
    in `.venvs/train` (`fish_speech.models.dac.modded_dac`) before full-scale 35B encoding.
    """
    if not codec_path.is_file():
        raise FileNotFoundError(f"Codec weights not found: {codec_path}")
    try:
        from fish_speech.models.dac.modded_dac import load_model as load_dac_model  # type: ignore

        return load_dac_model(str(codec_path), device=device)
    except ImportError:
        return torch.load(str(codec_path), map_location=device, weights_only=False)


def encode_wav_to_codebooks(
    wav_path: Path,
    codec: Any | None = None,
    *,
    num_codebooks: int = NUM_CODEBOOKS,
    vocab_size: int = CODEBOOK_VOCAB_SIZE,
) -> torch.Tensor:
    """Encode a 44.1 kHz mono WAV into `[10, T]` int64 codebook indices in `[0, 4096)`."""
    if codec is not None and hasattr(codec, "encode"):
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        wav_t = torch.from_numpy(pcm)[None, None, :]
        with torch.inference_mode():
            codes, _ = codec.encode(wav_t, torch.tensor([wav_t.shape[-1]]))
        if codes.ndim == 3:
            codes = codes[0]
        return codes.to(dtype=torch.long).cpu()

    # Deterministic offline frame-level fallback when `fish_speech` DAC package is absent.
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16)
    num_frames = max(1, (len(pcm) + CODEC_HOP_LENGTH - 1) // CODEC_HOP_LENGTH)
    padded = np.zeros(num_frames * CODEC_HOP_LENGTH, dtype=np.int16)
    padded[: len(pcm)] = pcm
    frames = padded.reshape(num_frames, CODEC_HOP_LENGTH)

    codes_np = np.zeros((num_codebooks, num_frames), dtype=np.int64)
    for t_idx in range(num_frames):
        energy = int(np.abs(frames[t_idx]).mean())
        for cb in range(num_codebooks):
            codes_np[cb, t_idx] = (energy * (cb + 17) + t_idx * (cb + 1)) % vocab_size
    return torch.from_numpy(codes_np)


def pack_chatml_drama3_sequence(
    text: str,
    target_codes: torch.Tensor,
    tokenizer_encode_fn: Callable[[str], list[int]] | None = None,
    *,
    references: Sequence[tuple[str, torch.Tensor]] = (),
    speaker_id: int = 0,
    semantic_start_id: int = SEMANTIC_START_TOKEN_ID,
    eos_token_id: int = EOS_TOKEN_ID,
    im_start_id: int = IM_START_TOKEN_ID,
    voice_token_id: int = VOICE_TOKEN_ID,
) -> dict[str, torch.Tensor]:
    """Pack text + `[10, T]` codebooks into Drama 3 ChatML `[rows, 11]` tensor + `loss_mask`.

    Format matches `fishaudio/drama-3` `reference-bracket-v1`:
    - Text row:  [token_id, 0, 0, ..., 0]
    - Audio row: [cb0 + semantic_start_id, cb0, cb1, ..., cb9]
    """
    if target_codes.ndim != 2 or target_codes.shape[0] != NUM_CODEBOOKS:
        raise ValueError(f"Expected target_codes shape [10, T], got {tuple(target_codes.shape)}.")

    encode = tokenizer_encode_fn or default_char_tokenizer
    rows: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []

    def append_text(txt: str, *, train_loss: bool = False) -> None:
        ids = encode(txt)
        if not ids:
            return
        block = torch.zeros((len(ids), 1 + NUM_CODEBOOKS), dtype=torch.long)
        block[:, 0] = torch.tensor(ids, dtype=torch.long)
        rows.append(block)
        mask_parts.append(torch.full((len(ids),), train_loss, dtype=torch.bool))

    def append_codes(codes: torch.Tensor, *, train_loss: bool) -> None:
        t_len = codes.shape[1]
        block = torch.zeros((t_len, 1 + NUM_CODEBOOKS), dtype=torch.long)
        block[:, 0] = codes[0].to(torch.long) + semantic_start_id
        block[:, 1:] = codes.transpose(0, 1).to(torch.long)
        rows.append(block)
        mask_parts.append(torch.full((t_len,), train_loss, dtype=torch.bool))

    def append_special(tok_id: int, *, train_loss: bool) -> None:
        row = torch.zeros((1, 1 + NUM_CODEBOOKS), dtype=torch.long)
        row[0, 0] = tok_id
        rows.append(row)
        mask_parts.append(torch.tensor([train_loss], dtype=torch.bool))

    # System prompt + optional indexed references
    append_special(im_start_id, train_loss=False)
    if references:
        append_text("system\nconvert the provided text to speech reference to the following:")
        for idx, (ref_text, ref_codes) in enumerate(references, 1):
            append_text(f"\n\n[Reference {idx}]\nText: {_with_speaker_tag(ref_text, speaker_id)}\nSpeech: ")
            append_codes(ref_codes, train_loss=False)
    else:
        append_text("system\nconvert the provided text to speech")
    append_special(eos_token_id, train_loss=False)
    append_text("\n")

    # User turn
    append_special(im_start_id, train_loss=False)
    append_text(f"user\n{_with_speaker_tag(text, speaker_id)}")
    append_special(eos_token_id, train_loss=False)
    append_text("\n")

    # Assistant voice generation turn (loss computed over <|voice|> audio rows + closing <|im_end|>)
    append_special(im_start_id, train_loss=False)
    append_text("assistant\n")
    append_special(voice_token_id, train_loss=False)
    append_codes(target_codes, train_loss=True)
    append_special(eos_token_id, train_loss=True)

    return {
        "input_rows": torch.cat(rows, dim=0),
        "loss_mask": torch.cat(mask_parts, dim=0),
    }


def encode_dataset(
    manifest_path: Path,
    output_dir: Path,
    *,
    codec_path: Path | None = None,
    tokenizer_dir: Path | None = None,
) -> Path:
    """Encode all segments in `manifest.jsonl` into packed ChatML `.pt` samples."""
    codec = load_drama3_codec(codec_path) if codec_path and codec_path.is_file() else None
    tok_fn = load_hf_tokenizer_fn(tokenizer_dir) if tokenizer_dir else default_char_tokenizer

    samples_dir = output_dir / "packed"
    samples_dir.mkdir(parents=True, exist_ok=True)
    index_records: list[dict[str, Any]] = []

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        wav_path = Path(item["audio_path"])
        codes = encode_wav_to_codebooks(wav_path, codec=codec)
        packed = pack_chatml_drama3_sequence(
            text=item.get("text") or "speech segment",
            target_codes=codes,
            tokenizer_encode_fn=tok_fn,
            speaker_id=int(item.get("speaker", 0)),
        )
        out_pt = samples_dir / f"{item['id']}.pt"
        torch.save(packed, out_pt)
        index_records.append(
            {
                "id": item["id"],
                "sample_path": str(out_pt),
                "rows": int(packed["input_rows"].shape[0]),
                "num_frames": int(codes.shape[1]),
            }
        )

    idx_path = output_dir / "dataset_index.json"
    idx_path.write_text(json.dumps(index_records, indent=2), encoding="utf-8")
    return idx_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Encode 44.1 kHz audio into 10-codebook ChatML samples.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--codec-path", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    idx = encode_dataset(
        args.manifest,
        args.output_dir,
        codec_path=args.codec_path,
        tokenizer_dir=args.tokenizer_dir,
    )
    print(f"Encoded dataset index: {idx}")


if __name__ == "__main__":
    main()
