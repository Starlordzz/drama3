"""Orthogonal profile + environment configuration resolver and hardware routing."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from core.detector import HardwareReport

DEFAULT_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class HardwareRoutingError(RuntimeError):
    """Raised when host hardware or platform cannot safely satisfy the selected profile."""


class TunnelConfig(BaseModel):
    enabled: bool = False
    provider: str = "cloudflared"
    bin_path: str = "cloudflared"
    protocol: str = "http2"


class GPUEnvConfig(BaseModel):
    passthrough_cuda_visible_devices: bool = True
    cuda_visible_devices: str | None = None
    tp_size: int = 1
    vocoder_gpu: int | None = None


class ResolvedConfig(BaseModel):
    """Final merged configuration combining hardware profile, env overrides, and CLI flags."""

    profile_name: str
    env_name: str
    backend: str
    model_id: str
    checkpoint_path: str | None = None
    gguf_filename: str | None = None
    codec_repo: str | None = None
    quantization: str = ""
    host: str = "127.0.0.1"
    port: int = 8080
    backend_port: int = 18080
    cache_dir: str = "./checkpoints"
    venvs_dir: str = "./.venvs"
    bin_dir: str = "./bin"
    log_dir: str = "./logs"
    background: bool = False
    disable_mmap_on_fuse: bool = False
    enable_cors: bool = True
    tunnel: TunnelConfig = Field(default_factory=TunnelConfig)
    gpu_env: GPUEnvConfig = Field(default_factory=GPUEnvConfig)
    engine_args: dict[str, Any] = Field(default_factory=dict)
    session_options: dict[str, Any] = Field(default_factory=dict)
    gpu_resident_components: list[str] = Field(default_factory=list)
    cpu_offload_components: list[str] = Field(default_factory=list)
    hardware: HardwareReport
    warnings: list[str] = Field(default_factory=list)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML object in {path}")
    return data


def load_profile_config(profile_name: str, configs_dir: Path | None = None) -> dict[str, Any]:
    cfg_root = configs_dir or DEFAULT_CONFIGS_DIR
    return _load_yaml(cfg_root / "profiles" / f"{profile_name}.yaml")


def load_env_config(env_name: str, configs_dir: Path | None = None) -> dict[str, Any]:
    cfg_root = configs_dir or DEFAULT_CONFIGS_DIR
    return _load_yaml(cfg_root / "envs" / f"{env_name}.yaml")


def select_profile_for_hardware(report: HardwareReport) -> str:
    """Route hardware to a profile following the exact 6-tier priority matrix."""
    gpu = report.primary_gpu
    plat = report.platform
    ram = report.system_ram_total_gb

    if gpu is not None:
        vram = gpu.vram_total_gb
        sm = gpu.sm_version

        # Priority 1: NVIDIA, VRAM >= 46GB and SM >= 80 (G4 96G / A100 80G / H100 / L40S)
        if vram >= 46.0 and sm >= 80:
            return "g4_a100_80g_fp8"

        # Priority 2: NVIDIA, 32GB <= VRAM < 46GB and SM >= 80 (A100 40G)
        if 32.0 <= vram < 46.0 and sm >= 80:
            return "a100_40g_int4"

        # Priority 3: NVIDIA, 22GB <= VRAM < 32GB (or >=32GB older SM<80 fallback such as V100)
        if vram >= 22.0:
            return "l4_24g_gguf"

        # Priority 4: NVIDIA, 12GB <= VRAM < 22GB (includes T4 15-16GB SM 75)
        if 12.0 <= vram < 22.0:
            return "t4_16g_gguf"

        # Priority 5: NVIDIA, 7.5GB <= VRAM < 12GB (8GB consumer GPUs) -> strict RAM >= 30GB
        if 7.5 <= vram < 12.0:
            if ram < 30.0:
                raise HardwareRoutingError(
                    f"Detected 8GB-class GPU '{gpu.name}' ({vram:.2f} GB VRAM), which requires "
                    f"system_ram >= 30 GB for 256-expert CPU offload, but only {ram:.2f} GB RAM was found. "
                    "Upgrade system RAM to >=32 GB or use a >=12 GB GPU."
                )
            return "gpu_8g_offload"

        raise HardwareRoutingError(
            f"Unsupported GPU VRAM '{gpu.name}' ({vram:.2f} GB VRAM, SM {sm}). "
            "Minimum supported NVIDIA VRAM is 7.5 GB (with >=30 GB system RAM)."
        )

    # Priority 6: Apple Silicon arm64 macOS with >=30GB unified memory
    if plat.os_type == "darwin" and plat.arch == "arm64":
        if ram < 30.0:
            raise HardwareRoutingError(
                f"Detected Apple Silicon Mac with {ram:.2f} GB unified memory; "
                "Drama 3 4-bit MLX requires >= 30 GB unified memory (32 GB+ recommended)."
            )
        return "mac_mlx"

    raise HardwareRoutingError(
        f"No compatible NVIDIA GPU or Apple Silicon (>=30 GB RAM) detected "
        f"(os={plat.os_type}, arch={plat.arch}, ram={ram:.2f} GB). "
        "Specify --profile manually if running a custom setup."
    )


def _validate_cross_constraints(
    report: HardwareReport,
    profile_name: str,
    profile_cfg: dict[str, Any],
) -> list[str]:
    """Validate platform/backend incompatibilities and resource thresholds."""
    warnings: list[str] = []
    backend = profile_cfg["backend"]
    plat = report.platform
    hw_req = profile_cfg.get("hardware", {})

    # Native Windows cannot run SGLang-Omni; guide user to WSL2 or audio.cpp GGUF profiles.
    if plat.os_type == "windows" and not plat.is_wsl2 and backend == "sglang_omni":
        raise HardwareRoutingError(
            f"Profile '{profile_name}' routes to backend 'sglang_omni', which is not supported "
            "on native Windows. Switch into WSL2 to run SGLang-Omni, or pass "
            "'--profile l4_24g_gguf' / '--profile gpu_8g_offload' to use the native audio.cpp GGUF backend."
        )

    # Enforce >=30GB RAM for 8GB offload even when manually forced.
    min_ram = float(hw_req.get("min_system_ram_gb", 0.0))
    if (profile_name == "gpu_8g_offload" or min_ram >= 30.0) and report.system_ram_total_gb < min_ram:
        raise HardwareRoutingError(
            f"Profile '{profile_name}' requires system_ram >= {min_ram:.0f} GB, "
            f"but detected only {report.system_ram_total_gb:.2f} GB."
        )

    # Reject SM < 80 on Marlin / FP8 SGLang profiles.
    min_sm = hw_req.get("min_sm")
    if (
        report.primary_gpu is not None
        and min_sm is not None
        and backend == "sglang_omni"
        and report.primary_gpu.sm_version < int(min_sm)
    ):
        raise HardwareRoutingError(
            f"Profile '{profile_name}' requires SM >= {min_sm} (e.g., Ampere/Ada/Hopper), "
            f"but GPU '{report.primary_gpu.name}' has SM {report.primary_gpu.sm_version}. "
            "Use '--profile t4_16g_gguf' or '--profile l4_24g_gguf' instead."
        )

    min_disk = float(hw_req.get("min_disk_free_gb", 0.0))
    if report.disk_free_gb < min_disk:
        warnings.append(
            f"Low disk space: {report.disk_free_gb:.2f} GB free, profile '{profile_name}' "
            f"recommends >= {min_disk:.0f} GB."
        )

    if plat.is_colab and not plat.is_drive_mounted:
        warnings.append(
            "Google Drive is not mounted at /content/drive/MyDrive; checkpoints will be stored "
            "ephemerally under /content/checkpoints."
        )

    return warnings


def _resolve_path_str(raw_path: str, base_dir: Path | None) -> str:
    if base_dir is None or raw_path.startswith("/") or (len(raw_path) > 1 and raw_path[1] == ":"):
        return raw_path
    return str((base_dir / raw_path).resolve())


def resolve_runtime_config(
    report: HardwareReport,
    profile: str = "auto",
    env: str = "auto",
    checkpoint: str | None = None,
    port: int | None = None,
    host: str | None = None,
    tp_size: int | None = None,
    vocoder_gpu: int | None = None,
    tunnel: bool | None = None,
    configs_dir: Path | None = None,
    project_root: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedConfig:
    """Resolve final merged configuration from hardware report, YAML configs, and CLI flags."""
    os_env = environ if environ is not None else os.environ
    cfg_root = configs_dir or DEFAULT_CONFIGS_DIR

    profile_name = select_profile_for_hardware(report) if profile == "auto" else profile
    profile_cfg = load_profile_config(profile_name, cfg_root)

    env_name = report.environment_guess if env == "auto" else env
    env_cfg = load_env_config(env_name, cfg_root)

    warnings = _validate_cross_constraints(report, profile_name, profile_cfg)

    # Base path decisions from env config
    cache_dir = str(env_cfg.get("cache_dir", "./checkpoints"))
    venvs_dir = str(env_cfg.get("venvs_dir", "./.venvs"))
    bin_dir = str(env_cfg.get("bin_dir", "./bin"))
    log_dir = str(env_cfg.get("log_dir", "./logs"))

    # Colab Drive persistence override: weights on Drive, venvs strictly on local /content
    if env_name == "colab" and report.platform.is_drive_mounted:
        cache_dir = str(env_cfg.get("drive_cache_dir", "/content/drive/MyDrive/drama3-studio/checkpoints"))

    # Linux server DRAMA3_CACHE_DIR override
    cache_env_var = env_cfg.get("cache_dir_env_var")
    if cache_env_var and os_env.get(str(cache_env_var)):
        cache_dir = str(os_env[str(cache_env_var)]).strip()
    elif env_name == "linux_server" and os_env.get("DRAMA3_CACHE_DIR"):
        cache_dir = str(os_env["DRAMA3_CACHE_DIR"]).strip()

    if project_root is not None:
        cache_dir = _resolve_path_str(cache_dir, project_root)
        venvs_dir = _resolve_path_str(venvs_dir, project_root)
        bin_dir = _resolve_path_str(bin_dir, project_root)
        log_dir = _resolve_path_str(log_dir, project_root)

    tunnel_raw = dict(env_cfg.get("tunnel", {}))
    if tunnel is not None:
        tunnel_raw["enabled"] = tunnel
    tunnel_cfg = TunnelConfig(**tunnel_raw)

    gpu_raw = dict(env_cfg.get("gpu", {}))
    if gpu_raw.get("passthrough_cuda_visible_devices", True) and report.platform.cuda_visible_devices is not None:
        gpu_raw["cuda_visible_devices"] = report.platform.cuda_visible_devices
    if tp_size is not None:
        gpu_raw["tp_size"] = tp_size
    if vocoder_gpu is not None:
        gpu_raw["vocoder_gpu"] = vocoder_gpu
    gpu_cfg = GPUEnvConfig(**gpu_raw)

    resolved_host = host if host is not None else str(env_cfg.get("host", "127.0.0.1"))
    resolved_port = port if port is not None else int(env_cfg.get("port", 8080))
    backend_port = int(env_cfg.get("backend_port", 18080))
    if backend_port == resolved_port:
        backend_port = resolved_port + 10000

    return ResolvedConfig(
        profile_name=profile_name,
        env_name=env_name,
        backend=str(profile_cfg["backend"]),
        model_id=str(profile_cfg["model_id"]),
        checkpoint_path=checkpoint,
        gguf_filename=profile_cfg.get("gguf_filename"),
        codec_repo=profile_cfg.get("codec_repo"),
        quantization=str(profile_cfg.get("quantization", "")),
        host=resolved_host,
        port=resolved_port,
        backend_port=backend_port,
        cache_dir=cache_dir,
        venvs_dir=venvs_dir,
        bin_dir=bin_dir,
        log_dir=log_dir,
        background=bool(env_cfg.get("background", False)),
        disable_mmap_on_fuse=bool(env_cfg.get("disable_mmap_on_fuse", False)),
        enable_cors=bool(env_cfg.get("enable_cors", True)),
        tunnel=tunnel_cfg,
        gpu_env=gpu_cfg,
        engine_args=dict(profile_cfg.get("engine_args", {})),
        session_options=dict(profile_cfg.get("session_options", {})),
        gpu_resident_components=list(profile_cfg.get("gpu_resident_components", [])),
        cpu_offload_components=list(profile_cfg.get("cpu_offload_components", [])),
        hardware=report,
        warnings=warnings,
    )
