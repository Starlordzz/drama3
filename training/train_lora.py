"""Drama 3 joint fine-tuning: Backbone Attention LoRA + Token Embeddings + Audio Decoder MTP."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

from core.detector import HardwareReport
from training.encode_codec import CODEBOOK_VOCAB_SIZE, NUM_CODEBOOKS, SEMANTIC_START_TOKEN_ID


class TrainingHardwareError(RuntimeError):
    """Raised when attempting full/pruned fine-tuning on unsupported low-VRAM hardware."""


def validate_training_hardware(
    report: HardwareReport,
    train_cfg: dict[str, Any],
    *,
    allow_smoke_test: bool = False,
) -> None:
    """Block 8GB and T4 GPUs for real training; direct users to A100/G4/L4 + GGUF export."""
    if allow_smoke_test:
        return
    gpu = report.primary_gpu
    if gpu is None:
        raise TrainingHardwareError(
            "No NVIDIA GPU detected for Drama 3 fine-tuning. Train on A100 (40G/80G), G4 (96G), "
            "or L4 (24G with pruned 64-expert base), then export GGUF for local deployment."
        )
    min_vram = float(train_cfg.get("min_train_vram_gb", 20.0))
    if gpu.vram_total_gb < min_vram or gpu.sm_version < 80 and not train_cfg.get("is_pruned_model", False):
        raise TrainingHardwareError(
            f"GPU '{gpu.name}' ({gpu.vram_total_gb:.2f} GB VRAM, SM {gpu.sm_version}) is insufficient "
            f"for training config '{train_cfg.get('name')}' (requires >= {min_vram:.0f} GB VRAM). "
            "Train on A100/G4 (full 35B) or L4 (pruned 64-expert), then export GGUF to deploy on 8GB/T4 GPUs."
        )


class LoRALinear(nn.Module):
    """Lightweight LoRA adapter wrapping a frozen Linear layer (`W + (alpha/r) * B @ A`)."""

    def __init__(self, base_layer: nn.Linear, r: int = 32, alpha: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = float(alpha) / float(max(1, r))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        dtype = base_layer.weight.dtype
        device = base_layer.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def merged_weight(self) -> torch.Tensor:
        return self.base_layer.weight.data + (self.lora_B.data @ self.lora_A.data) * self.scaling


class DummyFishOmniLayer(nn.Module):
    """Minimal hybrid attention + MoE layer mirroring `fishaudio/drama-3` naming."""

    def __init__(self, hidden_size: int, num_experts: int, layer_idx: int) -> None:
        super().__init__()
        # 3 linear_attention + 1 full_attention ratio from Drama 3 config
        if (layer_idx + 1) % 4 == 0:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.self_attn.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self._is_full = True
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(hidden_size, hidden_size, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(hidden_size, hidden_size, bias=False)
            self.linear_attn.in_proj_a = nn.Linear(hidden_size, hidden_size, bias=False)
            self.linear_attn.in_proj_b = nn.Linear(hidden_size, hidden_size, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self._is_full = False

        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp.experts = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "gate_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                        "up_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                        "down_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                    }
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_full:
            attn_out = self.self_attn.o_proj(
                self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)
            )
        else:
            attn_out = self.linear_attn.out_proj(
                self.linear_attn.in_proj_qkv(x)
                + self.linear_attn.in_proj_z(x)
                + self.linear_attn.in_proj_a(x)
                + self.linear_attn.in_proj_b(x)
            )
        h = x + attn_out
        router_logits = self.mlp.gate(h)
        top_vals, top_idx = torch.topk(router_logits, k=min(2, router_logits.shape[-1]), dim=-1)
        weights = F.softmax(top_vals, dim=-1)
        moe_out = self.mlp.shared_expert.down_proj(
            F.silu(self.mlp.shared_expert.gate_proj(h)) * self.mlp.shared_expert.up_proj(h)
        )
        for k_idx in range(top_idx.shape[-1]):
            # Route across first expert slot in smoke model while touching router weights
            exp = self.mlp.experts[0]
            e_out = exp["down_proj"](F.silu(exp["gate_proj"](h)) * exp["up_proj"](h))
            moe_out = moe_out + weights[..., k_idx : k_idx + 1] * e_out
        return h + moe_out


class DummyAudioDecoder(nn.Module):
    """Minimal Codebook-MTP Audio Decoder predicting residual codebooks CB1..CB9."""

    def __init__(self, hidden_size: int, codebook_vocab: int = 32, num_residual: int = 9) -> None:
        super().__init__()
        self.codebook_embeddings = nn.Embedding(codebook_vocab, hidden_size)
        self.shared_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_size, codebook_vocab, bias=False) for _ in range(num_residual)]
        )

    def forward(self, hidden: torch.Tensor, cb_inputs: torch.Tensor) -> list[torch.Tensor]:
        # cb_inputs: [B, S, 9] (CB0..CB8 shifted inputs for predicting CB1..CB9)
        base_h = F.silu(self.shared_proj(hidden))
        outputs: list[torch.Tensor] = []
        for idx, head in enumerate(self.heads):
            emb = self.codebook_embeddings(cb_inputs[..., idx].clamp(0, self.codebook_embeddings.num_embeddings - 1))
            outputs.append(head(base_h + emb))
        return outputs


class DummyFishOmniMoEModel(nn.Module):
    """Small-scale FishOmniModel mirror used for smoke verification and offline LoRA tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        codebook_vocab: int = 32,
        hidden_size: int = 16,
        num_layers: int = 4,
        num_experts: int = 4,
        semantic_start_id: int = 128,
    ) -> None:
        super().__init__()
        self.semantic_start_id = semantic_start_id
        self.codebook_vocab = codebook_vocab

        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.language_model.layers = nn.ModuleList(
            [DummyFishOmniLayer(hidden_size, num_experts, i) for i in range(num_layers)]
        )
        self.model.language_model.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.audio_decoder = DummyAudioDecoder(hidden_size, codebook_vocab=codebook_vocab, num_residual=9)

    def forward(self, input_rows: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # input_rows: [B, S, 11]
        token_ids = input_rows[..., 0]
        h = self.model.language_model.embed_tokens(token_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        h = self.model.language_model.norm(h)
        cb0_logits = self.lm_head(h)
        # Residual MTP takes backbone hidden + CB0..CB8 codes to predict CB1..CB9
        residual_logits = self.audio_decoder(h, input_rows[..., 1:10])
        return cb0_logits, residual_logits


def _inject_lora_modules(
    module: nn.Module,
    target_names: set[str],
    *,
    r: int,
    alpha: int,
    dropout: float,
    prefix: str = "",
) -> list[str]:
    replaced: list[str] = []
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        # Never inject LoRA into audio_decoder or mlp.experts
        if "audio_decoder" in full_name or ".experts." in full_name:
            continue
        if isinstance(child, nn.Linear) and child_name in target_names:
            setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            replaced.append(full_name)
        else:
            replaced.extend(
                _inject_lora_modules(
                    child,
                    target_names,
                    r=r,
                    alpha=alpha,
                    dropout=dropout,
                    prefix=full_name,
                )
            )
    return replaced


def apply_drama3_lora_and_unfreeze(model: nn.Module, train_cfg: dict[str, Any]) -> dict[str, int]:
    """Freeze entire model, inject backbone attention LoRA, and unfreeze embeddings + audio decoder."""
    for param in model.parameters():
        param.requires_grad_(False)

    lora_cfg = train_cfg.get("lora", {})
    r = int(lora_cfg.get("r", 32))
    alpha = int(lora_cfg.get("alpha", 32))
    dropout = float(lora_cfg.get("dropout", 0.05))
    targets = set(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))

    replaced = _inject_lora_modules(model, targets, r=r, alpha=alpha, dropout=dropout)

    unfreeze_cfg = train_cfg.get("unfreeze", {})
    unfreeze_embed = bool(unfreeze_cfg.get("embed_tokens", True))
    unfreeze_decoder = bool(unfreeze_cfg.get("audio_decoder", True))

    embed_params = 0
    decoder_params = 0
    lora_params = 0

    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)
            lora_params += param.numel()
        elif unfreeze_embed and "embed_tokens" in name:
            param.requires_grad_(True)
            embed_params += param.numel()
        elif unfreeze_decoder and "audio_decoder" in name:
            param.requires_grad_(True)
            decoder_params += param.numel()

    return {
        "lora_modules": len(replaced),
        "lora_params": lora_params,
        "embedding_params": embed_params,
        "audio_decoder_params": decoder_params,
    }


def build_optimizer_param_groups(model: nn.Module, train_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Build differential learning rate groups for LoRA (2e-4), Embeddings (2e-5), and Audio Decoder (5e-5)."""
    lora_lr = float(train_cfg.get("lora", {}).get("lr", 2.0e-4))
    emb_lr = float(train_cfg.get("unfreeze", {}).get("embedding_lr", 2.0e-5))
    dec_lr = float(train_cfg.get("unfreeze", {}).get("audio_decoder_lr", 5.0e-5))

    lora_params: list[nn.Parameter] = []
    emb_params: list[nn.Parameter] = []
    dec_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name or "lora_B" in name:
            lora_params.append(param)
        elif "embed_tokens" in name:
            emb_params.append(param)
        elif "audio_decoder" in name:
            dec_params.append(param)

    groups: list[dict[str, Any]] = []
    if lora_params:
        groups.append({"name": "backbone_lora", "params": lora_params, "lr": lora_lr})
    if emb_params:
        groups.append({"name": "token_embeddings", "params": emb_params, "lr": emb_lr})
    if dec_params:
        groups.append({"name": "audio_decoder", "params": dec_params, "lr": dec_lr})
    return groups


def compute_joint_drama3_loss(
    cb0_logits: torch.Tensor,
    residual_logits: list[torch.Tensor],
    target_rows: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    cb0_weight: float = 1.0,
    residual_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute CB0 semantic cross-entropy + weighted CB1..CB9 residual cross-entropy."""
    # Next-token shift on backbone CB0 stream
    shift_logits = cb0_logits[:, :-1, :].contiguous()
    shift_targets = target_rows[:, 1:, 0].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous()

    active_logits = shift_logits[shift_mask]
    active_targets = shift_targets[shift_mask]
    if active_targets.numel() == 0:
        raise ValueError("loss_mask produced zero active target tokens.")
    cb0_loss = F.cross_entropy(active_logits, active_targets)

    # Residual codebooks CB1..CB9 aligned on active audio frames (excluding non-audio EOS rows)
    audio_mask = loss_mask & (target_rows[..., 1] >= 0)
    res_losses: list[torch.Tensor] = []
    for cb_idx, head_logits in enumerate(residual_logits, start=2):
        res_targets = target_rows[..., cb_idx][audio_mask]
        res_act = head_logits[audio_mask]
        if res_targets.numel() > 0:
            res_losses.append(F.cross_entropy(res_act, res_targets))

    res_loss = torch.stack(res_losses).mean() if res_losses else torch.tensor(0.0, device=cb0_loss.device)
    total = cb0_weight * cb0_loss + residual_weight * res_loss
    return total, {
        "total_loss": float(total.detach().item()),
        "cb0_loss": float(cb0_loss.detach().item()),
        "residual_loss": float(res_loss.detach().item()),
    }


def save_training_artifacts(model: nn.Module, output_dir: Path, train_cfg: dict[str, Any]) -> Path:
    """Save LoRA adapters and unfrozen Embedding / Audio Decoder tensors as Safetensors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_tensors: dict[str, torch.Tensor] = {}
    unfrozen_tensors: dict[str, torch.Tensor] = {}

    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            lora_tensors[name] = param.detach().cpu()
        elif param.requires_grad:
            unfrozen_tensors[name] = param.detach().cpu()

    save_file(lora_tensors, str(output_dir / "lora_adapter.safetensors"))
    save_file(unfrozen_tensors, str(output_dir / "unfrozen_modules.safetensors"))
    meta = {
        "base_model": train_cfg.get("base_model", "fishaudio/drama-3"),
        "lora": train_cfg.get("lora", {}),
        "unfreeze": train_cfg.get("unfreeze", {}),
    }
    (output_dir / "adapter_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_dir


def build_deepspeed_zero_config(stage: int = 2, bf16: bool = True) -> dict[str, Any]:
    """Generate DeepSpeed ZeRO config dictionary for multi-GPU / 35B fine-tuning."""
    return {
        "bf16": {"enabled": bf16},
        "zero_optimization": {
            "stage": stage,
            "offload_optimizer": {"device": "cpu", "pin_memory": True} if stage >= 2 else None,
            "allgather_partitions": True,
            "reduce_scatter": True,
            "overlap_comm": True,
        },
        "gradient_clipping": 1.0,
    }


def load_real_model_for_training(train_cfg: dict[str, Any]) -> nn.Module:
    """Load real `fishaudio/drama-3` checkpoint for QLoRA / BF16 fine-tuning.

    TODO(upstream-fish-speech): Wire `fish_speech.models.text2semantic.fish_omni` model loader
    once upstream training weights & `transformers` custom `fish_omni` modeling class are installed
    inside `.venvs/train`.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    model_id = str(train_cfg["base_model"])
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if train_cfg.get("qlora_4bit", False):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if train_cfg.get("gradient_checkpointing", True) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def run_training(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    smoke_test: bool = False,
    max_steps_override: int | None = None,
) -> Path:
    """Execute Drama 3 joint fine-tuning loop and save adapter + unfrozen checkpoints."""
    train_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not smoke_test:
        from core.detector import probe_hardware

        validate_training_hardware(probe_hardware(), train_cfg, allow_smoke_test=False)
        model = load_real_model_for_training(train_cfg)
    else:
        model = DummyFishOmniMoEModel()

    apply_drama3_lora_and_unfreeze(model, train_cfg)
    param_groups = build_optimizer_param_groups(model, train_cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=float(train_cfg.get("training", {}).get("weight_decay", 0.01)),
    )

    idx_file = data_dir / "dataset_index.json"
    if smoke_test and not idx_file.is_file():
        rows = torch.randint(0, 32, (1, 16, 1 + NUM_CODEBOOKS), dtype=torch.long)
        rows[:, 8:, 0] = rows[:, 8:, 1] + 128
        mask = torch.zeros((1, 16), dtype=torch.bool)
        mask[:, 8:] = True
        batches = [{"input_rows": rows.squeeze(0), "loss_mask": mask.squeeze(0)}]
    else:
        records = json.loads(idx_file.read_text(encoding="utf-8"))
        batches = [torch.load(rec["sample_path"], map_location="cpu", weights_only=True) for rec in records]

    max_steps = max_steps_override or int(train_cfg.get("training", {}).get("max_steps", 10))
    loss_cfg = train_cfg.get("loss", {})
    cb0_w = float(loss_cfg.get("cb0_weight", 1.0))
    res_w = float(loss_cfg.get("residual_weight", 1.0))

    model.train()
    for step in range(max_steps):
        sample = batches[step % len(batches)]
        input_rows = sample["input_rows"].unsqueeze(0)
        loss_mask = sample["loss_mask"].unsqueeze(0)
        if smoke_test:
            # Clamp token IDs into dummy embedding range
            input_rows = input_rows.clone()
            input_rows[..., 0] = input_rows[..., 0] % model.model.language_model.embed_tokens.num_embeddings
            input_rows[..., 1:] = input_rows[..., 1:] % model.codebook_vocab

        cb0_logits, res_logits = model(input_rows)
        loss, _ = compute_joint_drama3_loss(
            cb0_logits,
            res_logits,
            input_rows,
            loss_mask,
            cb0_weight=cb0_w,
            residual_weight=res_w,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return save_training_artifacts(model, output_dir, train_cfg)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Fish Audio Drama 3.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("./checkpoints/lora_run"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--export-gguf", action="store_true")
    parser.add_argument("--quant", default="q4_k_m")
    args = parser.parse_args(argv)

    run_dir = run_training(
        args.config,
        args.data_dir,
        args.output_dir,
        smoke_test=args.smoke_test,
        max_steps_override=args.max_steps,
    )
    print(f"Saved training artifacts to: {run_dir}")

    if args.export_gguf:
        from training.export_model import export_checkpoint

        export_checkpoint(
            lora_dir=run_dir,
            output_dir=args.output_dir / "merged",
            to_gguf=True,
            quant=args.quant,
            smoke_test=args.smoke_test,
        )


if __name__ == "__main__":
    main()
