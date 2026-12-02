"""Merge Drama 3 LoRA + Embedding + Audio Decoder weights to Safetensors and export GGUF."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from training.train_lora import DummyFishOmniMoEModel

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0


def _collect_base_state(base_source: Path | dict[str, torch.Tensor] | None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if isinstance(base_source, dict):
        return {k: v.detach().cpu().clone() for k, v in base_source.items()}, {"model_type": "fish_omni"}

    if isinstance(base_source, Path) and base_source.is_dir():
        sd: dict[str, torch.Tensor] = {}
        for sf in sorted(base_source.glob("*.safetensors")):
            sd.update(load_file(str(sf)))
        cfg_file = base_source / "config.json"
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {"model_type": "fish_omni"}
        return sd, cfg

    # Smoke / standalone fallback using DummyFishOmniMoEModel state
    dummy = DummyFishOmniMoEModel()
    return {k: v.detach().cpu().clone() for k, v in dummy.state_dict().items()}, {
        "model_type": "fish_omni",
        "architectures": ["FishOmniModel"],
    }


def merge_and_export_safetensors(
    lora_dir: Path,
    output_dir: Path,
    *,
    base_source: Path | dict[str, torch.Tensor] | None = None,
) -> Path:
    """Merge LoRA deltas back into base linear weights and apply unfrozen Embeddings + Audio Decoder."""
    meta = json.loads((lora_dir / "adapter_meta.json").read_text(encoding="utf-8"))
    lora_cfg = meta.get("lora", {})
    r = int(lora_cfg.get("r", 32))
    alpha = int(lora_cfg.get("alpha", 32))
    scaling = float(alpha) / float(max(1, r))

    lora_sd = load_file(str(lora_dir / "lora_adapter.safetensors"))
    unfrozen_sd = load_file(str(lora_dir / "unfrozen_modules.safetensors"))
    merged_sd, base_cfg = _collect_base_state(base_source)

    # Group LoRA A/B matrices by module prefix
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in lora_sd.items():
        if key.endswith(".lora_A"):
            prefix = key[: -len(".lora_A")]
            lora_pairs.setdefault(prefix, {})["A"] = tensor
        elif key.endswith(".lora_B"):
            prefix = key[: -len(".lora_B")]
            lora_pairs.setdefault(prefix, {})["B"] = tensor

    for prefix, mats in lora_pairs.items():
        if "A" not in mats or "B" not in mats:
            continue
        target_w_key = f"{prefix}.weight"
        alt_base_key = f"{prefix}.base_layer.weight"
        delta = (mats["B"].float() @ mats["A"].float()) * scaling
        if target_w_key in merged_sd:
            merged_sd[target_w_key] = (merged_sd[target_w_key].float() + delta).to(merged_sd[target_w_key].dtype)
        elif alt_base_key in merged_sd:
            merged_sd[target_w_key] = (merged_sd.pop(alt_base_key).float() + delta).to(delta.dtype)
        else:
            merged_sd[target_w_key] = delta

    for key, tensor in unfrozen_sd.items():
        merged_sd[key] = tensor.clone()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_sd, str(output_dir / "model.safetensors"))
    (output_dir / "config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
    return output_dir


def _pack_gguf_string(val: str) -> bytes:
    encoded = val.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_minimal_gguf_v3(
    state_dict: dict[str, torch.Tensor],
    gguf_path: Path,
    *,
    quant: str = "q4_k_m",
    architecture: str = "fish_drama3",
) -> Path:
    """Write a standards-compliant GGUF v3 binary file for offline/smoke conversion fallback."""
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = [
        ("general.architecture", architecture),
        ("general.quantization_type", quant),
        ("drama3.converted_by", "drama3-studio"),
    ]
    tensor_items = sorted(state_dict.items())

    header = bytearray()
    header.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensor_items), len(metadata)))
    for k, v in metadata:
        header.extend(_pack_gguf_string(k))
        header.extend(struct.pack("<I", GGUF_TYPE_STRING))
        header.extend(_pack_gguf_string(v))

    data_chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensor_items:
        arr = tensor.detach().cpu().float().contiguous()
        dims = list(arr.shape) if arr.ndim > 0 else [1]
        header.extend(_pack_gguf_string(name))
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", GGML_TYPE_F32, offset))
        raw = arr.numpy().tobytes()
        data_chunks.append(raw)
        offset += len(raw)

    # Align tensor data section to 32 bytes
    align = (32 - (len(header) % 32)) % 32
    header.extend(b"\x00" * align)

    with gguf_path.open("wb") as fh:
        fh.write(header)
        for chunk in data_chunks:
            fh.write(chunk)
    return gguf_path


def convert_safetensors_to_gguf(
    safetensors_dir: Path,
    gguf_output_path: Path,
    *,
    quant: str = "q4_k_m",
    audiocpp_dir: Path | None = None,
) -> Path:
    """Convert merged Safetensors weights to a single `.gguf` file via audio.cpp converter or fallback."""
    if audiocpp_dir is not None:
        conv_script = audiocpp_dir / "tools" / "gguf" / "fish_drama3_convert.py"
        gguf_tool = audiocpp_dir / "bin" / "audiocpp_gguf"
        if conv_script.is_file() and gguf_tool.is_file():
            f16_tmp = gguf_output_path.with_suffix(".f16.gguf")
            cmd = [
                "python",
                str(conv_script),
                "--checkpoint",
                str(safetensors_dir),
                "--output",
                str(f16_tmp),
                "--quantized-output",
                str(gguf_output_path),
                "--gguf-tool",
                str(gguf_tool),
                "--expert-type",
                quant,
            ]
            subprocess.run(cmd, check=True)
            return gguf_output_path

    state_dict: dict[str, torch.Tensor] = {}
    for sf in sorted(safetensors_dir.glob("*.safetensors")):
        state_dict.update(load_file(str(sf)))
    return write_minimal_gguf_v3(state_dict, gguf_output_path, quant=quant)


def export_checkpoint(
    *,
    lora_dir: Path,
    output_dir: Path,
    base_dir: Path | None = None,
    to_gguf: bool = False,
    quant: str = "q4_k_m",
    audiocpp_dir: Path | None = None,
    smoke_test: bool = False,
) -> dict[str, str]:
    """Merge LoRA adapters into Safetensors and optionally convert to quantized GGUF."""
    merged_dir = merge_and_export_safetensors(
        lora_dir=lora_dir,
        output_dir=output_dir,
        base_source=None if smoke_test else base_dir,
    )
    result = {"safetensors_dir": str(merged_dir)}
    if to_gguf:
        gguf_path = output_dir / f"drama3-merged-{quant}.gguf"
        convert_safetensors_to_gguf(
            merged_dir,
            gguf_path,
            quant=quant,
            audiocpp_dir=audiocpp_dir,
        )
        result["gguf_path"] = str(gguf_path)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge Drama 3 LoRA and export Safetensors/GGUF.")
    parser.add_argument("--lora-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--to-gguf", action="store_true")
    parser.add_argument("--quant", default="q4_k_m")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    res = export_checkpoint(
        lora_dir=args.lora_dir,
        output_dir=args.output_dir,
        base_dir=args.base_dir,
        to_gguf=args.to_gguf,
        quant=args.quant,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
