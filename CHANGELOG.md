# Changelog

## 0.1.0 - 2026-12-02

### Features
- Add zero-torch hardware/platform detector, 6-tier GPU routing resolver, and `uv`-isolated environment manager (`core/`, `configs/`)
- Add SGLang-Omni, `audio.cpp` GGUF (with 8GB VRAM CPU-expert offload), and Apple Silicon MLX inference adapters (`runtime/`)
- Add unified FastAPI gateway (`/health`, `/v1/tts`, `/v1/audio/speech`) with silent-waveform retry and trailing-silence trimming guardrails (`server/`)
- Add Drama 3 self-training pipeline: FFmpeg + Silero VAD preprocessing, 44.1 kHz 10-codebook ChatML sequence packing, MoE router-hit pruning, differential-LR LoRA + Embedding + Audio Decoder fine-tuning, and Safetensors/GGUF export (`training/`)
- Add unified `cli.py`, 4-cell Google Colab bootstrap notebook, `Dockerfile`, and full unit/smoke test suite (`tests/`)

### Documentation
- Document Colab, Windows/WSL2/macOS, and Linux server deployment workflows, 8GB VRAM offload requirements, and Fish Audio Community License v1.0 notice (`README.md`)
