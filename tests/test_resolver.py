"""Unit tests for all 10 hardware routing, platform override, and guardrail scenarios."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.detector import GPUDevice, HardwareReport, PlatformInfo, detect_environment_name
from core.env_manager import IsolatedEnvManager
from core.resolver import HardwareRoutingError, resolve_runtime_config


def _make_report(
    *,
    gpu_name: str | None = None,
    vram_gb: float = 0.0,
    sm: int = 0,
    ram_gb: float = 64.0,
    disk_gb: float = 100.0,
    os_type: str = "linux",
    arch: str = "x86_64",
    is_wsl2: bool = False,
    is_colab: bool = False,
    is_drive_mounted: bool = False,
    cuda_visible_devices: str | None = None,
) -> HardwareReport:
    gpus = []
    if gpu_name is not None:
        gpus.append(
            GPUDevice(
                index=0,
                name=gpu_name,
                vram_total_gb=vram_gb,
                vram_free_gb=vram_gb - 0.5,
                compute_capability=f"{sm // 10}.{sm % 10}",
                sm_version=sm,
            )
        )
    plat = PlatformInfo(
        os_type=os_type,
        arch=arch,
        is_wsl2=is_wsl2,
        is_colab=is_colab,
        is_drive_mounted=is_drive_mounted,
        cuda_visible_devices=cuda_visible_devices,
    )
    return HardwareReport(
        gpus=gpus,
        primary_gpu=gpus[0] if gpus else None,
        system_ram_total_gb=ram_gb,
        system_ram_available_gb=ram_gb - 4.0,
        disk_free_gb=disk_gb,
        platform=plat,
        environment_guess=detect_environment_name(plat),
    )


def test_scenario_01_g4_96gb() -> None:
    report = _make_report(gpu_name="NVIDIA RTX PRO 6000 / G4", vram_gb=96.0, sm=100)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "g4_a100_80g_fp8"
    assert cfg.backend == "sglang_omni"
    assert cfg.model_id == "fishaudio/drama-3"
    assert cfg.engine_args["attention_backend"] == "triton"


def test_scenario_02_a100_80gb() -> None:
    report = _make_report(gpu_name="NVIDIA A100-SXM4-80GB", vram_gb=80.0, sm=80)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "g4_a100_80g_fp8"
    assert cfg.backend == "sglang_omni"
    assert cfg.model_id == "fishaudio/drama-3"


def test_scenario_03_a100_40gb() -> None:
    report = _make_report(gpu_name="NVIDIA A100-PCIE-40GB", vram_gb=40.0, sm=80)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "a100_40g_int4"
    assert cfg.backend == "sglang_omni"
    assert cfg.model_id == "fishaudio/drama-3-int4"


def test_scenario_04_l4_24gb() -> None:
    report = _make_report(gpu_name="NVIDIA L4", vram_gb=24.0, sm=89)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "l4_24g_gguf"
    assert cfg.backend == "audio_cpp_gguf"
    assert cfg.session_options["moe_cpu_expert_layers"] == 0


def test_scenario_05_t4_16gb_sm75() -> None:
    report = _make_report(gpu_name="Tesla T4", vram_gb=15.0, sm=75)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "t4_16g_gguf"
    assert cfg.backend == "audio_cpp_gguf"
    # T4 SM 7.5 must never route to sglang_omni Marlin INT4
    assert cfg.backend != "sglang_omni"


def test_scenario_06_rtx4060_8gb_with_32gb_ram() -> None:
    report = _make_report(gpu_name="NVIDIA GeForce RTX 4060", vram_gb=8.0, sm=89, ram_gb=32.0, is_wsl2=True)
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "gpu_8g_offload"
    assert cfg.backend == "audio_cpp_gguf"
    assert cfg.session_options["moe_cpu_expert_layers"] == 40
    assert set(cfg.gpu_resident_components) == {"attention", "shared_expert", "audio_decoder", "codec"}
    assert "routed_experts_256" in cfg.cpu_offload_components


def test_scenario_07_rtx4060_8gb_with_16gb_ram_rejected() -> None:
    report = _make_report(gpu_name="NVIDIA GeForce RTX 4060", vram_gb=8.0, sm=89, ram_gb=16.0, is_wsl2=True)
    with pytest.raises(HardwareRoutingError, match="30 GB"):
        resolve_runtime_config(report)


def test_scenario_08_windows_native_blocks_sglang_and_allows_gguf() -> None:
    report = _make_report(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_gb=80.0,
        sm=80,
        os_type="windows",
        is_wsl2=False,
    )
    with pytest.raises(HardwareRoutingError, match="WSL2"):
        resolve_runtime_config(report)

    # Explicit GGUF profile override works on native Windows
    cfg = resolve_runtime_config(report, profile="l4_24g_gguf")
    assert cfg.backend == "audio_cpp_gguf"


def test_scenario_09_colab_with_mounted_drive() -> None:
    report = _make_report(
        gpu_name="NVIDIA L4",
        vram_gb=24.0,
        sm=89,
        is_colab=True,
        is_drive_mounted=True,
    )
    cfg = resolve_runtime_config(report)
    assert cfg.env_name == "colab"
    assert cfg.cache_dir == "/content/drive/MyDrive/drama3-studio/checkpoints"
    # Venv must remain on local /content disk to avoid Drive FUSE bottleneck
    assert cfg.venvs_dir == "/content/drama3_venvs"
    assert cfg.log_dir == "/content/logs"
    assert cfg.background is True


def test_scenario_10_apple_silicon_48gb() -> None:
    report = _make_report(
        gpu_name=None,
        ram_gb=48.0,
        os_type="darwin",
        arch="arm64",
    )
    cfg = resolve_runtime_config(report)
    assert cfg.profile_name == "mac_mlx"
    assert cfg.backend == "mlx"
    assert cfg.model_id == "mlx-community/fish-audio-drama-3-4bit"


def test_linux_server_env_overrides_and_env_manager_dry_run() -> None:
    report = _make_report(
        gpu_name="NVIDIA A100-SXM4-80GB",
        vram_gb=80.0,
        sm=80,
        cuda_visible_devices="1",
    )
    cfg = resolve_runtime_config(
        report,
        checkpoint="/data/custom/drama3-ft",
        port=9000,
        environ={"DRAMA3_CACHE_DIR": "/nvme/drama3_cache"},
    )
    assert cfg.env_name == "linux_server"
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9000
    assert cfg.cache_dir == "/nvme/drama3_cache"
    assert cfg.checkpoint_path == "/data/custom/drama3-ft"
    assert cfg.gpu_env.cuda_visible_devices == "1"

    mgr = IsolatedEnvManager(cfg)
    setup_res = mgr.setup_required(with_training=False, dry_run=True)
    assert setup_res.initialized_envs == ["sglang"]
    assert Path(setup_res.venvs_root) == Path("./.venvs")
