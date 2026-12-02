"""Unit tests for zero-torch hardware and platform detection."""

from __future__ import annotations

import subprocess
import sys

from core.detector import (
    detect_environment_name,
    detect_gpus,
    detect_platform,
    parse_nvidia_smi_output,
    probe_hardware,
)


def test_detector_never_imports_torch() -> None:
    report = probe_hardware(
        gpus=parse_nvidia_smi_output("0, NVIDIA L4, 24576, 24000, 8.9\n"),
        platform_info=detect_platform(
            environ={},
            path_exists_fn=lambda _: False,
            system_name="Linux",
            machine_arch="x86_64",
            kernel_release="6.8.0-generic",
        ),
        system_ram_total_gb=64.0,
        system_ram_available_gb=50.0,
        disk_free_gb=120.0,
    )
    assert report.primary_gpu is not None
    assert report.primary_gpu.sm_version == 89
    assert "torch" not in sys.modules


def test_parse_nvidia_smi_and_cuda_visible_devices() -> None:
    sample_csv = (
        "0, NVIDIA GeForce RTX 4060, 8188, 7900, 8.9\n"
        "1, NVIDIA A100-SXM4-80GB, 81920, 80000, 8.0\n"
    )
    all_gpus = parse_nvidia_smi_output(sample_csv)
    assert len(all_gpus) == 2
    assert all_gpus[0].vram_total_gb == 8.0
    assert all_gpus[1].vram_total_gb == 80.0
    assert all_gpus[1].sm_version == 80

    def fake_runner(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=0, stdout=sample_csv, stderr="")

    filtered = detect_gpus(environ={"CUDA_VISIBLE_DEVICES": "1"}, runner=fake_runner)
    assert len(filtered) == 1
    assert filtered[0].index == 1
    assert filtered[0].name == "NVIDIA A100-SXM4-80GB"


def test_platform_detection_colab_wsl2_windows_macos() -> None:
    colab = detect_platform(
        environ={"COLAB_GPU": "A100", "COLAB_RELEASE_TAG": "release-colab"},
        path_exists_fn=lambda p: p in ("/content", "/content/drive/MyDrive"),
        system_name="Linux",
        machine_arch="x86_64",
        kernel_release="6.1.85+",
    )
    assert colab.is_colab is True
    assert colab.is_drive_mounted is True
    assert detect_environment_name(colab) == "colab"

    wsl2 = detect_platform(
        environ={"WSL_DISTRO_NAME": "Ubuntu"},
        path_exists_fn=lambda _: False,
        system_name="Linux",
        machine_arch="x86_64",
        kernel_release="6.6.0-microsoft-standard-WSL2",
    )
    assert wsl2.is_wsl2 is True
    assert detect_environment_name(wsl2) == "local_pc"

    win = detect_platform(
        environ={},
        path_exists_fn=lambda _: False,
        system_name="Windows",
        machine_arch="AMD64",
        kernel_release="10.0.22631",
    )
    assert win.os_type == "windows"
    assert win.is_wsl2 is False
    assert detect_environment_name(win) == "local_pc"

    mac = detect_platform(
        environ={},
        path_exists_fn=lambda _: False,
        system_name="Darwin",
        machine_arch="arm64",
        kernel_release="24.1.0",
    )
    assert mac.os_type == "darwin"
    assert mac.arch == "arm64"
    assert detect_environment_name(mac) == "local_pc"
