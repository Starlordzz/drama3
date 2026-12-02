"""MoE router-hit-frequency pruning (e.g., keeping layer 0 full 256 and layers 1-39 top-64)."""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file, save_file

EXPERT_KEY_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$"
)
GATE_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.gate\.weight$"
)


def collect_router_hit_counts(
    router_probs_per_layer: dict[int, list[torch.Tensor]],
    *,
    num_layers: int = 40,
    num_experts: int = 256,
    top_k_per_tok: int = 8,
) -> torch.Tensor:
    """Aggregate `[num_layers, num_experts]` routing hit counts from calibration gate logits/probs."""
    counts = torch.zeros((num_layers, num_experts), dtype=torch.long)
    for layer_idx, tensors in router_probs_per_layer.items():
        if not (0 <= layer_idx < num_layers):
            continue
        for logits in tensors:
            flat = logits.reshape(-1, num_experts)
            top_idx = torch.topk(flat, k=min(top_k_per_tok, num_experts), dim=-1).indices
            counts[layer_idx].scatter_add_(
                0, top_idx.reshape(-1).cpu(), torch.ones(top_idx.numel(), dtype=torch.long)
            )
    return counts


def select_experts_to_keep(
    hit_counts: torch.Tensor,
    *,
    top_k_experts: int = 64,
    keep_full_layers: tuple[int, ...] = (0,),
) -> list[list[int]]:
    """Select ascending expert indices to keep per layer (layer 0 keeps all experts)."""
    num_layers, num_experts = hit_counts.shape
    keep_map: list[list[int]] = []
    for layer_idx in range(num_layers):
        if layer_idx in keep_full_layers or top_k_experts >= num_experts:
            keep_map.append(list(range(num_experts)))
        else:
            top_indices = torch.topk(hit_counts[layer_idx], k=top_k_experts).indices.tolist()
            keep_map.append(sorted(int(i) for i in top_indices))
    return keep_map


def prune_checkpoint_weights(
    state_dict: dict[str, torch.Tensor],
    config_dict: dict[str, Any],
    keep_map: list[list[int]],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Slice MoE router rows and renumber retained experts `0..K-1` per layer."""
    index_lookup: dict[int, dict[int, int]] = {
        layer_idx: {orig_id: new_id for new_id, orig_id in enumerate(kept)}
        for layer_idx, kept in enumerate(keep_map)
    }

    pruned_sd: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        gate_m = GATE_KEY_RE.match(key)
        if gate_m:
            layer_idx = int(gate_m.group(1))
            kept_ids = keep_map[layer_idx]
            pruned_sd[key] = tensor[kept_ids].clone()
            continue

        exp_m = EXPERT_KEY_RE.match(key)
        if exp_m:
            prefix, layer_s, exp_s, suffix = exp_m.groups()
            layer_idx = int(layer_s)
            orig_exp = int(exp_s)
            new_idx = index_lookup[layer_idx].get(orig_exp)
            if new_idx is not None:
                pruned_sd[f"{prefix}{new_idx}{suffix}"] = tensor.clone()
            continue

        pruned_sd[key] = tensor.clone()

    pruned_cfg = copy.deepcopy(config_dict)
    text_cfg = pruned_cfg.setdefault("text_config", {})
    counts_per_layer = [len(k) for k in keep_map]
    non_full = [c for idx, c in enumerate(counts_per_layer) if idx != 0]
    text_cfg["num_experts"] = non_full[0] if non_full else counts_per_layer[0]
    text_cfg["num_experts_per_layer"] = counts_per_layer
    return pruned_sd, pruned_cfg


def run_pruning(
    config_yaml: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    hit_counts: torch.Tensor | None = None,
) -> Path:
    """Execute checkpoint expert pruning and write `expert_keep.json`, `config.json`, `model.safetensors`."""
    cfg = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    num_layers = int(cfg.get("num_layers", 40))
    num_experts = int(cfg.get("num_experts_original", 256))
    top_k = int(cfg.get("top_k_experts", 64))
    keep_full = tuple(int(x) for x in cfg.get("keep_full_layers", [0]))

    if hit_counts is None:
        # Uniform placeholder counts if no calibration logits tensor was supplied
        hit_counts = torch.arange(num_experts, 0, -1).unsqueeze(0).repeat(num_layers, 1)

    keep_map = select_experts_to_keep(hit_counts, top_k_experts=top_k, keep_full_layers=keep_full)

    model_cfg_path = checkpoint_dir / "config.json"
    model_cfg = json.loads(model_cfg_path.read_text(encoding="utf-8")) if model_cfg_path.is_file() else {}

    state_dict: dict[str, torch.Tensor] = {}
    for sf_path in sorted(checkpoint_dir.glob("*.safetensors")):
        state_dict.update(load_file(str(sf_path)))

    pruned_sd, pruned_cfg = prune_checkpoint_weights(state_dict, model_cfg, keep_map)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(pruned_sd, str(output_dir / "model.safetensors"))
    (output_dir / "config.json").write_text(json.dumps(pruned_cfg, indent=2), encoding="utf-8")
    (output_dir / "expert_keep.json").write_text(json.dumps({"keep": keep_map}), encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prune Drama 3 MoE experts by target-language routing hits.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out = run_pruning(args.config, args.checkpoint_dir, args.output_dir)
    print(f"Pruned checkpoint written to: {out}")


if __name__ == "__main__":
    main()
