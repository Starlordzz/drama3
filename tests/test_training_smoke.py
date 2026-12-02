"""Smoke tests for Drama 3 LoRA, Embedding/Audio Decoder unfreezing, joint loss, pruning, and export."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _run_in_train_venv() -> None:
    root = Path(__file__).resolve().parent.parent
    train_py = root / ".venvs" / "train" / "bin" / "python"
    if not train_py.exists():
        pytest.fail(f"Isolated training venv not found at {train_py}")
    proc = subprocess.run(
        [str(train_py), "-m", "pytest", __file__, "-v"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Training smoke test failed in .venvs/train:\n{proc.stdout}\n{proc.stderr}"


def test_training_pipeline_smoke_suite(tmp_path: Path) -> None:
    """Verify freeze/unfreeze mask, differential LRs, joint loss, pruning, and Safetensors/GGUF export."""
    if not HAS_TORCH:
        _run_in_train_venv()
        return

    import torch

    from core.detector import GPUDevice, HardwareReport, PlatformInfo
    from training.encode_codec import NUM_CODEBOOKS, pack_chatml_drama3_sequence
    from training.export_model import GGUF_MAGIC, export_checkpoint
    from training.prune_experts import (
        collect_router_hit_counts,
        prune_checkpoint_weights,
        select_experts_to_keep,
    )
    from training.train_lora import (
        DummyFishOmniMoEModel,
        TrainingHardwareError,
        apply_drama3_lora_and_unfreeze,
        build_optimizer_param_groups,
        compute_joint_drama3_loss,
        save_training_artifacts,
        validate_training_hardware,
    )

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "training" / "lora_35b_a100.yaml"
    train_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # 1. Hardware guard blocks 8GB and T4 GPUs
    low_gpu = GPUDevice(
        index=0, name="Tesla T4", vram_total_gb=15.0, vram_free_gb=14.0, compute_capability="7.5", sm_version=75
    )
    low_report = HardwareReport(
        gpus=[low_gpu],
        primary_gpu=low_gpu,
        system_ram_total_gb=32.0,
        system_ram_available_gb=28.0,
        disk_free_gb=100.0,
        platform=PlatformInfo(os_type="linux", arch="x86_64"),
        environment_guess="linux_server",
    )
    with pytest.raises(TrainingHardwareError):
        validate_training_hardware(low_report, train_cfg, allow_smoke_test=False)

    # 2. ChatML 10-codebook sequence packing
    dummy_codes = torch.randint(0, 32, (NUM_CODEBOOKS, 6), dtype=torch.long)
    ref_codes = torch.randint(0, 32, (NUM_CODEBOOKS, 4), dtype=torch.long)
    packed = pack_chatml_drama3_sequence(
        text="[sighs] Testing Drama 3 training.",
        target_codes=dummy_codes,
        references=[("Reference voice sample.", ref_codes)],
        semantic_start_id=128,
        eos_token_id=2,
        im_start_id=1,
        voice_token_id=3,
    )
    assert packed["input_rows"].shape[1] == 11
    assert packed["loss_mask"].sum().item() == 7  # 6 audio frames + 1 closing eos

    # 3. Freeze/unfreeze state & differential learning rates on DummyFishOmniMoEModel
    model = DummyFishOmniMoEModel(vocab_size=256, codebook_vocab=32, hidden_size=16, num_layers=4, num_experts=4)
    # Use small LoRA rank override or config default r=32; both work cleanly on dummy model
    summary = apply_drama3_lora_and_unfreeze(model, train_cfg)
    assert summary["lora_modules"] > 0

    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert param.requires_grad is True, f"{name} should be trainable"
        elif "embed_tokens" in name:
            assert param.requires_grad is True, f"{name} should be trainable"
        elif "audio_decoder" in name:
            assert param.requires_grad is True, f"{name} should be trainable"
        else:
            assert param.requires_grad is False, f"{name} must stay frozen"

    groups = build_optimizer_param_groups(model, train_cfg)
    lrs = {g["name"]: g["lr"] for g in groups}
    assert lrs == {
        "backbone_lora": pytest.approx(2.0e-4),
        "token_embeddings": pytest.approx(2.0e-5),
        "audio_decoder": pytest.approx(5.0e-5),
    }

    # 4. Joint CB0 + CB1..CB9 loss forward & backward pass
    input_rows = packed["input_rows"].unsqueeze(0).clone()
    input_rows[..., 0] = input_rows[..., 0] % 256
    loss_mask = packed["loss_mask"].unsqueeze(0)

    optimizer = torch.optim.AdamW(groups)
    cb0_logits, res_logits = model(input_rows)
    loss, metrics = compute_joint_drama3_loss(cb0_logits, res_logits, input_rows, loss_mask)
    assert torch.isfinite(loss)
    assert metrics["cb0_loss"] > 0.0
    assert metrics["residual_loss"] > 0.0

    optimizer.zero_grad()
    loss.backward()

    # Check gradients exist on LoRA, embed_tokens, and audio_decoder; None on frozen experts
    assert model.model.language_model.embed_tokens.weight.grad is not None
    assert model.audio_decoder.heads[0].weight.grad is not None
    lora_grads = [
        p.grad for n, p in model.named_parameters() if "lora_B" in n and p.grad is not None
    ]
    assert len(lora_grads) > 0 and any(g.abs().sum().item() > 0 for g in lora_grads)
    assert model.model.language_model.layers[0].mlp.experts[0]["gate_proj"].weight.grad is None
    optimizer.step()

    # 5. Save training artifacts + merge Safetensors + export GGUF
    run_dir = tmp_path / "lora_run"
    save_training_artifacts(model, run_dir, train_cfg)
    assert (run_dir / "lora_adapter.safetensors").is_file()
    assert (run_dir / "unfrozen_modules.safetensors").is_file()

    out_dir = tmp_path / "exported"
    res = export_checkpoint(lora_dir=run_dir, output_dir=out_dir, to_gguf=True, quant="q4_k_m", smoke_test=True)
    assert (Path(res["safetensors_dir"]) / "model.safetensors").is_file()
    gguf_file = Path(res["gguf_path"])
    assert gguf_file.is_file()
    assert int.from_bytes(gguf_file.read_bytes()[:4], "little") == GGUF_MAGIC

    # 6. MoE pruning preserves layer 0 all experts and layers 1-3 top-2
    fake_hits = collect_router_hit_counts(
        {i: [torch.tensor([[10.0, 1.0, 9.0, 2.0]])] for i in range(4)},
        num_layers=4,
        num_experts=4,
        top_k_per_tok=2,
    )
    keep_map = select_experts_to_keep(fake_hits, top_k_experts=2, keep_full_layers=(0,))
    assert keep_map[0] == [0, 1, 2, 3]
    assert keep_map[1] == [0, 2]

    pruned_sd, pruned_cfg = prune_checkpoint_weights(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        {"text_config": {"num_experts": 4}},
        keep_map,
    )
    assert pruned_cfg["text_config"]["num_experts_per_layer"] == [4, 2, 2, 2]
    assert pruned_sd["model.language_model.layers.1.mlp.gate.weight"].shape[0] == 2
