"""Core hardware probing, profile/environment routing, and isolated venv management.

This package strictly avoids importing heavy ML dependencies (such as torch).
"""

from core.detector import (
    GPUDevice,
    HardwareReport,
    PlatformInfo,
    detect_environment_name,
    detect_gpus,
    detect_platform,
    parse_nvidia_smi_output,
    probe_hardware,
)
from core.env_manager import EnvSetupResult, IsolatedEnvManager
from core.resolver import (
    HardwareRoutingError,
    ResolvedConfig,
    load_env_config,
    load_profile_config,
    resolve_runtime_config,
    select_profile_for_hardware,
)

__all__ = [
    "EnvSetupResult",
    "GPUDevice",
    "HardwareReport",
    "HardwareRoutingError",
    "IsolatedEnvManager",
    "PlatformInfo",
    "ResolvedConfig",
    "detect_environment_name",
    "detect_gpus",
    "detect_platform",
    "load_env_config",
    "load_profile_config",
    "parse_nvidia_smi_output",
    "probe_hardware",
    "resolve_runtime_config",
    "select_profile_for_hardware",
]
