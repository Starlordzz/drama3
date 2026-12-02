"""Unified CLI entry point for drama3-studio (thin core, zero torch dependency)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import httpx
import typer
import uvicorn

from core.detector import detect_environment_name, probe_hardware
from core.env_manager import IsolatedEnvManager
from core.resolver import (
    GPUEnvConfig,
    HardwareRoutingError,
    ResolvedConfig,
    TunnelConfig,
    load_env_config,
    resolve_runtime_config,
)
from server.gateway import create_gateway_app

app = typer.Typer(
    name="drama3",
    help="Drama 3 Studio: self-training, MoE pruning, and cross-GPU deployment CLI.",
    add_completion=False,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_path_str(raw_path: str) -> str:
    if raw_path.startswith("/") or (len(raw_path) > 1 and raw_path[1] == ":"):
        return raw_path
    return str((PROJECT_ROOT / raw_path).resolve())


def _build_demo_resolved_config(
    *,
    env: str = "auto",
    port: int = 8080,
    host: str | None = None,
    tunnel: bool | None = None,
) -> ResolvedConfig:
    """Build a zero-torch fallback ResolvedConfig for the Chinese Web Studio demo mode."""
    report = probe_hardware(PROJECT_ROOT)
    env_name = report.environment_guess if env == "auto" else env
    env_cfg = load_env_config(env_name, PROJECT_ROOT / "configs")

    cache_dir = str(env_cfg.get("cache_dir", "./checkpoints"))
    if env_name == "colab" and report.platform.is_drive_mounted:
        cache_dir = str(env_cfg.get("drive_cache_dir", "/content/drive/MyDrive/drama3-studio/checkpoints"))
    venvs_dir = str(env_cfg.get("venvs_dir", "./.venvs"))
    bin_dir = str(env_cfg.get("bin_dir", "./bin"))
    log_dir = str(env_cfg.get("log_dir", "./logs"))

    tunnel_raw = dict(env_cfg.get("tunnel", {}))
    if tunnel is not None:
        tunnel_raw["enabled"] = tunnel

    gpu_raw = dict(env_cfg.get("gpu", {}))
    if report.platform.cuda_visible_devices is not None:
        gpu_raw["cuda_visible_devices"] = report.platform.cuda_visible_devices

    return ResolvedConfig(
        profile_name="demo_preview",
        env_name=env_name,
        backend="demo_synth",
        model_id="fishaudio/drama-3 (中文导播台演示合成器)",
        host=host if host is not None else str(env_cfg.get("host", "127.0.0.1")),
        port=port,
        backend_port=int(env_cfg.get("backend_port", 18080)),
        cache_dir=_resolve_path_str(cache_dir),
        venvs_dir=_resolve_path_str(venvs_dir),
        bin_dir=_resolve_path_str(bin_dir),
        log_dir=_resolve_path_str(log_dir),
        background=bool(env_cfg.get("background", False)),
        disable_mmap_on_fuse=bool(env_cfg.get("disable_mmap_on_fuse", False)),
        enable_cors=bool(env_cfg.get("enable_cors", True)),
        tunnel=TunnelConfig(**tunnel_raw),
        gpu_env=GPUEnvConfig(**gpu_raw),
        engine_args={
            "max_reference_audio_seconds": 60.0,
            "max_prompt_rows": 8192,
            "frames_per_second": 21.5332,
            "forbid_seed": False,
            "omit_default_top_k": True,
        },
        hardware=report,
    )


def _resolve_or_exit(
    *,
    profile: str = "auto",
    env: str = "auto",
    checkpoint: str | None = None,
    port: int | None = None,
    host: str | None = None,
    tunnel: bool | None = None,
) -> ResolvedConfig:
    report = probe_hardware(PROJECT_ROOT)
    try:
        return resolve_runtime_config(
            report,
            profile=profile,
            env=env,
            checkpoint=checkpoint,
            port=port,
            host=host,
            tunnel=tunnel,
            configs_dir=PROJECT_ROOT / "configs",
            project_root=PROJECT_ROOT,
        )
    except (HardwareRoutingError, FileNotFoundError, ValueError) as exc:
        typer.secho(f"[ERROR] {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def probe(
    profile: str = typer.Option("auto", "--profile", help="Hardware profile name or 'auto'."),
    env: str = typer.Option("auto", "--env", help="Runtime environment ('colab', 'local_pc', 'linux_server', or 'auto')."),
) -> None:
    """Probe host hardware, platform, disk/RAM checks, and matched profile/env as JSON."""
    report = probe_hardware(PROJECT_ROOT)
    try:
        resolved = resolve_runtime_config(
            report,
            profile=profile,
            env=env,
            configs_dir=PROJECT_ROOT / "configs",
            project_root=PROJECT_ROOT,
        )
        payload = {
            "status": "ok",
            "hardware": report.model_dump(),
            "resolved": {
                "profile": resolved.profile_name,
                "env": resolved.env_name,
                "backend": resolved.backend,
                "model_id": resolved.model_id,
                "gguf_filename": resolved.gguf_filename,
                "host": resolved.host,
                "port": resolved.port,
                "cache_dir": resolved.cache_dir,
                "venvs_dir": resolved.venvs_dir,
                "bin_dir": resolved.bin_dir,
                "log_dir": resolved.log_dir,
                "background": resolved.background,
            },
            "validation": {
                "ram_ok": True,
                "disk_ok": not any("Low disk space" in w for w in resolved.warnings),
                "warnings": resolved.warnings,
            },
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    except (HardwareRoutingError, FileNotFoundError, ValueError) as exc:
        err_payload = {
            "status": "error",
            "error": str(exc),
            "hardware": report.model_dump(),
        }
        typer.echo(json.dumps(err_payload, indent=2, ensure_ascii=False))
        raise typer.Exit(code=1) from exc


@app.command()
def setup(
    profile: str = typer.Option("auto", "--profile", help="Hardware profile name or 'auto'."),
    env: str = typer.Option("auto", "--env", help="Environment name or 'auto'."),
    with_training: bool = typer.Option(False, "--with-training", help="Also initialize isolated .venvs/train."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print planned setup actions without executing."),
) -> None:
    """Initialize only the isolated backend venv or native audio.cpp binary required for this host."""
    resolved = _resolve_or_exit(profile=profile, env=env)
    mgr = IsolatedEnvManager(resolved)
    result = mgr.setup_required(with_training=with_training, dry_run=dry_run)
    typer.echo(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


@app.command()
def serve(
    profile: str = typer.Option("auto", "--profile", help="Hardware profile name or 'auto'."),
    env: str = typer.Option("auto", "--env", help="Environment name or 'auto'."),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Override model path or local .gguf checkpoint."),
    port: int = typer.Option(8080, "--port", help="Gateway listen port."),
    host: Optional[str] = typer.Option(None, "--host", help="Override gateway bind host."),
    foreground: bool = typer.Option(False, "--foreground", help="Force foreground mode (disables Colab background daemon)."),
    tunnel: Optional[bool] = typer.Option(None, "--tunnel/--no-tunnel", help="Enable/disable cloudflared tunnel."),
    demo: bool = typer.Option(False, "--demo", help="Launch zero-torch Chinese Web Studio demo mode without 37GB weights."),
) -> None:
    """Launch the matching inference backend (or demo studio) and unified FastAPI gateway."""
    if demo:
        resolved = _build_demo_resolved_config(env=env, port=port, host=host, tunnel=tunnel)
    else:
        resolved = _resolve_or_exit(
            profile=profile,
            env=env,
            checkpoint=checkpoint,
            port=port,
            host=host,
            tunnel=tunnel,
        )

    if resolved.background and not foreground:
        log_dir = Path(resolved.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "gateway.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "serve",
            "--profile",
            resolved.profile_name,
            "--env",
            resolved.env_name,
            "--port",
            str(resolved.port),
            "--host",
            resolved.host,
            "--foreground",
        ]
        if demo or resolved.backend == "demo_synth":
            cmd.append("--demo")
        if resolved.checkpoint_path:
            cmd.extend(["--checkpoint", resolved.checkpoint_path])
        if resolved.tunnel.enabled:
            cmd.append("--tunnel")

        with log_path.open("a", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=str(PROJECT_ROOT),
            )
        health_url = f"http://127.0.0.1:{resolved.port}/health"
        ready = False
        tunnel_url: str | None = None
        for _ in range(20):
            if proc.poll() is not None:
                break
            try:
                resp = httpx.get(health_url, timeout=1.0)
                if resp.status_code == 200:
                    ready = True
                    tunnel_url = resp.json().get("tunnel_url")
                    if not resolved.tunnel.enabled or tunnel_url:
                        break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)

        typer.echo(
            json.dumps(
                {
                    "status": "started_background",
                    "pid": proc.pid,
                    "url": f"http://{resolved.host}:{resolved.port}",
                    "tunnel_url": tunnel_url,
                    "log_file": str(log_path),
                    "ready": ready,
                    "profile": resolved.profile_name,
                    "backend": resolved.backend,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    gateway_app = create_gateway_app(resolved)
    uvicorn.run(gateway_app, host=resolved.host, port=resolved.port, log_level="info")


@app.command()
def ui(
    port: int = typer.Option(8080, "--port", help="Web Studio listen port."),
    host: Optional[str] = typer.Option(None, "--host", help="Override bind host."),
    live: bool = typer.Option(False, "--live", help="Attach real GPU inference backend instead of demo mode."),
    profile: str = typer.Option("auto", "--profile", help="Hardware profile when --live is enabled."),
    env: str = typer.Option("auto", "--env", help="Environment override."),
    checkpoint: Optional[str] = typer.Option(None, "--checkpoint", help="Optional custom checkpoint path."),
    foreground: bool = typer.Option(False, "--foreground", help="Run in foreground instead of Colab background daemon."),
    tunnel: Optional[bool] = typer.Option(None, "--tunnel/--no-tunnel", help="Enable/disable cloudflared tunnel."),
) -> None:
    """One-command launcher for the Chinese Web Studio (`Drama 3 Studio · 中文语音导播台`)."""
    serve(
        profile=profile,
        env=env,
        checkpoint=checkpoint,
        port=port,
        host=host,
        foreground=foreground,
        tunnel=tunnel,
        demo=not live,
    )


@app.command("prep-data")
def prep_data(
    input_dir: Path = typer.Option(..., "--input-dir", help="Raw audio/video + .lab/.jsonl directory."),
    output_dir: Path = typer.Option(..., "--output-dir", help="Output dataset directory."),
    codec_path: Optional[Path] = typer.Option(None, "--codec-path", help="Optional local Drama 3 codec.pth."),
    tokenizer_dir: Optional[Path] = typer.Option(None, "--tokenizer-dir", help="Optional checkpoint directory with tokenizer.json."),
    asr: str = typer.Option("none", "--asr", help="ASR fallback when transcripts are missing ('none', 'faster-whisper', 'funasr')."),
    profile: str = typer.Option("auto", "--profile"),
    env: str = typer.Option("auto", "--env"),
) -> None:
    """Clean audio via FFmpeg, segment via Silero VAD, and encode 10-codebook ChatML dataset."""
    resolved = _resolve_or_exit(profile=profile, env=env)
    mgr = IsolatedEnvManager(resolved)
    out_resolved = output_dir.resolve()
    manifest_path = out_resolved / "manifest.jsonl"

    extra_env = {"PYTHONPATH": str(PROJECT_ROOT)}
    prep_args = [
        "-m",
        "training.data_prep",
        "--input-dir",
        str(input_dir.resolve()),
        "--output-dir",
        str(out_resolved),
        "--asr",
        asr,
    ]
    encode_args = [
        "-m",
        "training.encode_codec",
        "--manifest",
        str(manifest_path),
        "--output-dir",
        str(out_resolved),
    ]
    if codec_path:
        encode_args.extend(["--codec-path", str(codec_path.resolve())])
    if tokenizer_dir:
        encode_args.extend(["--tokenizer-dir", str(tokenizer_dir.resolve())])

    mgr.run_in_venv("train", prep_args, cwd=PROJECT_ROOT, extra_env=extra_env)
    mgr.run_in_venv("train", encode_args, cwd=PROJECT_ROOT, extra_env=extra_env)
    typer.echo(f"Dataset ready at {out_resolved}")


@app.command()
def train(
    config: Path = typer.Option(..., "--config", help="Training YAML config under configs/training/."),
    data_dir: Path = typer.Option(..., "--data-dir", help="Encoded dataset directory from prep-data."),
    output_dir: Path = typer.Option(Path("./checkpoints/lora_run"), "--output-dir", help="Training run output directory."),
    export_gguf: bool = typer.Option(False, "--export-gguf", help="Merge LoRA and export GGUF after training."),
    quant: str = typer.Option("q4_k_m", "--quant", help="GGUF quantization preset."),
    smoke_test: bool = typer.Option(False, "--smoke-test", help="Run lightweight CPU/dummy-model verification."),
    profile: str = typer.Option("auto", "--profile"),
    env: str = typer.Option("auto", "--env"),
) -> None:
    """Run LoRA + Token Embedding + Audio Decoder joint fine-tuning inside `.venvs/train`."""
    resolved = _resolve_or_exit(profile=profile, env=env)
    mgr = IsolatedEnvManager(resolved)
    args = [
        "-m",
        "training.train_lora",
        "--config",
        str(config.resolve()),
        "--data-dir",
        str(data_dir.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
        "--quant",
        quant,
    ]
    if export_gguf:
        args.append("--export-gguf")
    if smoke_test:
        args.append("--smoke-test")
    mgr.run_in_venv("train", args, cwd=PROJECT_ROOT, extra_env={"PYTHONPATH": str(PROJECT_ROOT)})


@app.command()
def export(
    lora_dir: Path = typer.Option(..., "--lora-dir", help="Directory containing trained adapter artifacts."),
    output_dir: Path = typer.Option(..., "--output-dir", help="Export destination directory."),
    base_dir: Optional[Path] = typer.Option(None, "--base-dir", help="Optional local base Safetensors directory."),
    to_gguf: bool = typer.Option(False, "--to-gguf", help="Convert merged Safetensors into a single GGUF file."),
    quant: str = typer.Option("q4_k_m", "--quant", help="Target GGUF quantization format."),
    smoke_test: bool = typer.Option(False, "--smoke-test", help="Merge against dummy model state for smoke tests."),
    profile: str = typer.Option("auto", "--profile"),
    env: str = typer.Option("auto", "--env"),
) -> None:
    """Merge trained LoRA + Embedding + Audio Decoder weights and optionally export GGUF."""
    resolved = _resolve_or_exit(profile=profile, env=env)
    mgr = IsolatedEnvManager(resolved)
    args = [
        "-m",
        "training.export_model",
        "--lora-dir",
        str(lora_dir.resolve()),
        "--output-dir",
        str(output_dir.resolve()),
        "--quant",
        quant,
    ]
    if base_dir:
        args.extend(["--base-dir", str(base_dir.resolve())])
    if to_gguf:
        args.append("--to-gguf")
    if smoke_test:
        args.append("--smoke-test")
    mgr.run_in_venv("train", args, cwd=PROJECT_ROOT, extra_env={"PYTHONPATH": str(PROJECT_ROOT)})


if __name__ == "__main__":
    app()
