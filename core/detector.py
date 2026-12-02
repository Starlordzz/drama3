"""Zero-torch hardware and platform detector for drama3-studio."""

from __future__ import annotations

import os
import platform as std_platform
import shutil
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import psutil
from pydantic import BaseModel, Field


class GPUDevice(BaseModel):
    """Detected NVIDIA GPU attributes."""

    index: int
    name: str
    vendor: str = "nvidia"
    vram_total_gb: float
    vram_free_gb: float | None = None
    compute_capability: str
    sm_version: int


class PlatformInfo(BaseModel):
    """Detected host OS, CPU architecture, and runtime platform flags."""

    os_type: str  # "linux", "windows", "darwin"
    arch: str  # "x86_64", "arm64", etc.
    release: str = ""
    is_wsl2: bool = False
    is_colab: bool = False
    is_drive_mounted: bool = False
    cuda_visible_devices: str | None = None


class HardwareReport(BaseModel):
    """Complete hardware and environment probe report."""

    gpus: list[GPUDevice] = Field(default_factory=list)
    primary_gpu: GPUDevice | None = None
    system_ram_total_gb: float
    system_ram_available_gb: float
    disk_free_gb: float
    platform: PlatformInfo
    environment_guess: str


def parse_compute_capability(cap_str: str) -> tuple[str, int]:
    """Convert compute capability string like '8.0' or '7.5' or '10.0' to (str, sm_int)."""
    cleaned = cap_str.strip()
    if not cleaned:
        return "0.0", 0
    parts = cleaned.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return f"{major}.{minor}", major * 10 + minor
    except ValueError:
        return cleaned, 0


def parse_nvidia_smi_output(raw_csv: str) -> list[GPUDevice]:
    """Parse `nvidia-smi --format=csv,noheader,nounits` output into GPUDevice objects.

    Supports both 5-column (`index, name, memory.total, memory.free, compute_cap`)
    and 4-column (`index, name, memory.total, compute_cap`) formats.
    """
    devices: list[GPUDevice] = []
    for line in raw_csv.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            name = parts[1]
            vram_total_mib = float(parts[2])
            if len(parts) >= 5:
                vram_free_mib: float | None = float(parts[3])
                cap_raw = parts[4]
            else:
                vram_free_mib = None
                cap_raw = parts[3]
        except ValueError:
            continue

        cap_norm, sm_version = parse_compute_capability(cap_raw)
        devices.append(
            GPUDevice(
                index=index,
                name=name,
                vendor="nvidia",
                vram_total_gb=round(vram_total_mib / 1024.0, 2),
                vram_free_gb=(round(vram_free_mib / 1024.0, 2) if vram_free_mib is not None else None),
                compute_capability=cap_norm,
                sm_version=sm_version,
            )
        )
    return devices


def _filter_visible_gpus(gpus: list[GPUDevice], cuda_visible_devices: str | None) -> list[GPUDevice]:
    if cuda_visible_devices is None:
        return gpus
    val = cuda_visible_devices.strip()
    if val in ("", "-1", "none", "NoDevFiles"):
        return []
    if val.lower() == "all":
        return gpus
    tokens = [t.strip() for t in val.split(",") if t.strip()]
    if all(t.isdigit() for t in tokens):
        allowed = [int(t) for t in tokens]
        by_idx = {g.index: g for g in gpus}
        return [by_idx[i] for i in allowed if i in by_idx]
    return gpus


def detect_gpus(
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> list[GPUDevice]:
    """Detect NVIDIA GPUs via `nvidia-smi` without importing torch."""
    env = environ if environ is not None else os.environ
    run_fn = runner if runner is not None else subprocess.run
    smi_bin = shutil.which("nvidia-smi") if runner is None else "nvidia-smi"
    if not smi_bin:
        return []

    cmd = [
        smi_bin,
        "--query-gpu=index,name,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = run_fn(cmd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout:
        return []

    devices = parse_nvidia_smi_output(proc.stdout)
    return _filter_visible_gpus(devices, env.get("CUDA_VISIBLE_DEVICES"))


def _normalize_os_type(raw_system: str) -> str:
    lower = raw_system.strip().lower()
    if lower.startswith("win"):
        return "windows"
    if lower == "darwin" or "mac" in lower:
        return "darwin"
    return "linux"


def _normalize_arch(raw_machine: str) -> str:
    lower = raw_machine.strip().lower()
    if lower in ("aarch64", "arm64"):
        return "arm64"
    if lower in ("amd64", "x86_64", "x64"):
        return "x86_64"
    return lower


def detect_platform(
    environ: Mapping[str, str] | None = None,
    path_exists_fn: Callable[[str], bool] | None = None,
    system_name: str | None = None,
    machine_arch: str | None = None,
    kernel_release: str | None = None,
) -> PlatformInfo:
    """Detect OS, CPU arch, WSL2, Google Colab, and Google Drive mount state."""
    env = environ if environ is not None else os.environ
    exists_fn = path_exists_fn if path_exists_fn is not None else os.path.exists

    os_type = _normalize_os_type(system_name or std_platform.system())
    arch = _normalize_arch(machine_arch or std_platform.machine())
    release = kernel_release if kernel_release is not None else std_platform.release()

    is_wsl2 = os_type == "linux" and bool(
        env.get("WSL_DISTRO_NAME")
        or env.get("WSL_INTEROP")
        or "microsoft" in release.lower()
        or "wsl" in release.lower()
    )

    is_colab = os_type == "linux" and bool(
        env.get("COLAB_RELEASE_TAG")
        or env.get("COLAB_GPU")
        or exists_fn("/content")
    )
    is_drive_mounted = bool(is_colab and exists_fn("/content/drive/MyDrive"))

    return PlatformInfo(
        os_type=os_type,
        arch=arch,
        release=release,
        is_wsl2=is_wsl2,
        is_colab=is_colab,
        is_drive_mounted=is_drive_mounted,
        cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES"),
    )


def detect_environment_name(platform_info: PlatformInfo) -> str:
    """Map PlatformInfo to an environment config name under `configs/envs/`."""
    if platform_info.is_colab:
        return "colab"
    if platform_info.is_wsl2 or platform_info.os_type in ("windows", "darwin"):
        return "local_pc"
    return "linux_server"


def probe_hardware(
    target_path: str | Path = ".",
    environ: Mapping[str, str] | None = None,
    path_exists_fn: Callable[[str], bool] | None = None,
    gpus: list[GPUDevice] | None = None,
    platform_info: PlatformInfo | None = None,
    system_ram_total_gb: float | None = None,
    system_ram_available_gb: float | None = None,
    disk_free_gb: float | None = None,
) -> HardwareReport:
    """Collect GPU, memory, disk, and platform facts with zero torch dependency."""
    env = environ if environ is not None else os.environ
    plat = platform_info if platform_info is not None else detect_platform(
        environ=env, path_exists_fn=path_exists_fn
    )
    detected_gpus = gpus if gpus is not None else detect_gpus(environ=env)
    primary_gpu = max(detected_gpus, key=lambda g: g.vram_total_gb) if detected_gpus else None

    if system_ram_total_gb is None or system_ram_available_gb is None:
        vm = psutil.virtual_memory()
        ram_total = round(vm.total / (1024**3), 2) if system_ram_total_gb is None else system_ram_total_gb
        ram_avail = (
            round(vm.available / (1024**3), 2)
            if system_ram_available_gb is None
            else system_ram_available_gb
        )
    else:
        ram_total = system_ram_total_gb
        ram_avail = system_ram_available_gb

    if disk_free_gb is None:
        probe_dir = Path(target_path)
        if not probe_dir.exists():
            probe_dir = Path(".")
        usage = shutil.disk_usage(probe_dir)
        disk_free = round(usage.free / (1024**3), 2)
    else:
        disk_free = disk_free_gb

    env_guess = detect_environment_name(plat)
    return HardwareReport(
        gpus=detected_gpus,
        primary_gpu=primary_gpu,
        system_ram_total_gb=ram_total,
        system_ram_available_gb=ram_avail,
        disk_free_gb=disk_free,
        platform=plat,
        environment_guess=env_guess,
    )
