"""Isolated virtual environment and native audio.cpp binary manager powered by uv."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from core.resolver import ResolvedConfig


class EnvSetupResult(BaseModel):
    """Result summary for environment/binary setup."""

    backend: str
    venvs_root: str
    bin_dir: str
    initialized_envs: list[str] = Field(default_factory=list)
    commands_planned: list[list[str]] = Field(default_factory=list)
    binary_paths: dict[str, str] = Field(default_factory=dict)


class IsolatedEnvManager:
    """Creates and executes isolated backend/training venvs without polluting thin core."""

    SGLANG_REPO = "https://github.com/sgl-project/sglang-omni.git"
    AUDIOCPP_REPO = "https://github.com/0xShug0/audio.cpp.git"

    def __init__(
        self,
        config: ResolvedConfig,
        python_version: str = "3.11",
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.config = config
        self.python_version = python_version
        self._runner = runner or subprocess.run

    @property
    def venvs_root(self) -> Path:
        return Path(self.config.venvs_dir)

    @property
    def bin_dir(self) -> Path:
        return Path(self.config.bin_dir)

    def venv_dir(self, name: str) -> Path:
        return self.venvs_root / name

    def venv_python(self, name: str) -> Path:
        root = self.venv_dir(name)
        if os.name == "nt":
            return root / "Scripts" / "python.exe"
        return root / "bin" / "python"

    def venv_executable(self, name: str, exe_name: str) -> Path:
        root = self.venv_dir(name)
        if os.name == "nt":
            return root / "Scripts" / f"{exe_name}.exe"
        return root / "bin" / exe_name

    def audiocpp_binary(self, binary_name: str = "audiocpp_server") -> Path:
        suffix = ".exe" if os.name == "nt" else ""
        return self.bin_dir / f"{binary_name}{suffix}"

    def _uv_bin(self) -> str:
        uv_path = shutil.which("uv")
        if not uv_path:
            raise RuntimeError(
                "'uv' executable not found on PATH. Install uv via 'pip install uv' or "
                "'curl -LsSf https://astral.sh/uv/install.sh | sh'."
            )
        return uv_path

    def _uv_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        # Copy mode avoids hardlink errors across WSL2 /mnt/d NTFS and Colab overlayfs.
        env["UV_LINK_MODE"] = "copy"
        if extra:
            env.update(extra)
        return env

    def _run_cmd(self, cmd: Sequence[str], dry_run: bool, cwd: Path | None = None) -> None:
        if dry_run:
            return
        self._runner(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=self._uv_env(),
            check=True,
        )

    def ensure_venv(self, name: str, packages: Sequence[str], *, prerelease: bool = False, dry_run: bool = False) -> list[list[str]]:
        uv = self._uv_bin() if not dry_run else (shutil.which("uv") or "uv")
        vdir = self.venv_dir(name)
        py = self.venv_python(name)
        cmds: list[list[str]] = []

        if not vdir.exists():
            if not dry_run:
                vdir.parent.mkdir(parents=True, exist_ok=True)
            create_cmd = [uv, "venv", str(vdir), "--python", self.python_version, "--link-mode=copy"]
            cmds.append(create_cmd)
            self._run_cmd(create_cmd, dry_run)

        if packages:
            install_cmd = [uv, "pip", "install", "--python", str(py), "--link-mode=copy"]
            if prerelease:
                install_cmd.extend(["--prerelease=allow"])
            install_cmd.extend(packages)
            cmds.append(install_cmd)
            self._run_cmd(install_cmd, dry_run)
        return cmds

    def setup_sglang(self, dry_run: bool = False) -> list[list[str]]:
        uv = self._uv_bin() if not dry_run else (shutil.which("uv") or "uv")
        cmds = self.ensure_venv("sglang", ["huggingface_hub>=0.24.0"], dry_run=dry_run)
        py = self.venv_python("sglang")
        src_dir = self.venv_dir("sglang") / "src" / "sglang-omni"

        if not src_dir.exists():
            clone_cmd = ["git", "clone", "--depth", "1", self.SGLANG_REPO, str(src_dir)]
            cmds.append(clone_cmd)
            if not dry_run:
                src_dir.parent.mkdir(parents=True, exist_ok=True)
            self._run_cmd(clone_cmd, dry_run)

        install_cmd = [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "--link-mode=copy",
            "--prerelease=allow",
            "-e",
            f"{src_dir}[fishaudio]",
        ]
        cmds.append(install_cmd)
        self._run_cmd(install_cmd, dry_run)
        return cmds

    def setup_mlx(self, dry_run: bool = False) -> list[list[str]]:
        return self.ensure_venv(
            "mlx",
            ["mlx-audio>=0.6.2", "huggingface_hub>=0.24.0"],
            prerelease=True,
            dry_run=dry_run,
        )

    def setup_train(self, dry_run: bool = False) -> list[list[str]]:
        packages = [
            "torch",
            "transformers",
            "peft",
            "accelerate",
            "safetensors",
            "pyyaml",
            "numpy",
            "soundfile",
            "huggingface_hub",
            "tqdm",
        ]
        if self.config.hardware.platform.os_type == "linux":
            packages.extend(["bitsandbytes", "deepspeed"])
        return self.ensure_venv("train", packages, dry_run=dry_run)

    def setup_audiocpp(self, dry_run: bool = False) -> tuple[list[list[str]], dict[str, str]]:
        cmds: list[list[str]] = []
        server_bin = self.audiocpp_binary("audiocpp_server")
        cli_bin = self.audiocpp_binary("audiocpp_cli")
        gguf_bin = self.audiocpp_binary("audiocpp_gguf")
        paths = {
            "audiocpp_server": str(server_bin),
            "audiocpp_cli": str(cli_bin),
            "audiocpp_gguf": str(gguf_bin),
        }
        if server_bin.exists():
            return cmds, paths

        src_dir = self.bin_dir / "src" / "audio.cpp"
        if not dry_run:
            self.bin_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.exists():
            clone_cmd = ["git", "clone", "--depth", "1", self.AUDIOCPP_REPO, str(src_dir)]
            cmds.append(clone_cmd)
            self._run_cmd(clone_cmd, dry_run)

        has_cuda = self.config.hardware.primary_gpu is not None
        if self.config.hardware.platform.os_type == "windows" and not self.config.hardware.platform.is_wsl2:
            preset = "windows-cuda-release" if has_cuda else "windows-cpu-release"
            build_cmd = [
                "powershell",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(src_dir / "scripts" / "build_windows.ps1"),
                "-Preset",
                preset,
                "-ModelSet",
                "custom",
                "-Models",
                "fish_drama3",
                "-Target",
                "audiocpp_server",
            ]
        else:
            cuda_flag = "on" if has_cuda else "off"
            build_cmd = [
                "bash",
                str(src_dir / "scripts" / "build_linux.sh"),
                "--cuda",
                cuda_flag,
                "--models",
                "fish_drama3",
            ]
        cmds.append(build_cmd)
        self._run_cmd(build_cmd, dry_run, cwd=src_dir if src_dir.exists() else None)

        if not dry_run:
            for name in ("audiocpp_server", "audiocpp_cli", "audiocpp_gguf"):
                suffix = ".exe" if os.name == "nt" else ""
                candidates = list((src_dir / "build").glob(f"*/bin/{name}{suffix}"))
                if candidates:
                    shutil.copy2(candidates[0], self.audiocpp_binary(name))
        return cmds, paths

    def setup_required(self, *, with_training: bool = False, dry_run: bool = False) -> EnvSetupResult:
        """Initialize only the runtime/binary required for the resolved profile (plus optional train venv)."""
        planned: list[list[str]] = []
        initialized: list[str] = []
        binary_paths: dict[str, str] = {}

        backend = self.config.backend
        if backend == "sglang_omni":
            planned.extend(self.setup_sglang(dry_run=dry_run))
            initialized.append("sglang")
        elif backend == "audio_cpp_gguf":
            cmds, binary_paths = self.setup_audiocpp(dry_run=dry_run)
            planned.extend(cmds)
            initialized.append("audio_cpp")
        elif backend == "mlx":
            planned.extend(self.setup_mlx(dry_run=dry_run))
            initialized.append("mlx")
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        if with_training:
            planned.extend(self.setup_train(dry_run=dry_run))
            initialized.append("train")

        return EnvSetupResult(
            backend=backend,
            venvs_root=str(self.venvs_root),
            bin_dir=str(self.bin_dir),
            initialized_envs=initialized,
            commands_planned=planned,
            binary_paths=binary_paths,
        )

    def run_in_venv(
        self,
        venv_name: str,
        args: Sequence[str],
        *,
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run a Python module or script inside an isolated venv."""
        py = self.venv_python(venv_name)
        if not py.exists():
            raise RuntimeError(
                f"Isolated venv '{venv_name}' does not exist at {py}. "
                f"Run 'python cli.py setup --with-training' first."
            )
        cmd = [str(py), *args]
        return self._runner(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=self._uv_env(extra_env),
            check=check,
        )
