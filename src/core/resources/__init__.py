"""计算资源管理抽象与内置 Provider 注册导出。"""

from core.resources.base import (
    BaseResourceManager,
    ResourceExecutionContext,
    ResourceReleaseError,
    ResourceState,
)
from core.resources.device import (
    VALID_VRAM_REQUIREMENT_MODES,
    normalize_vram_requirement_mode,
    verify_visible_gpu_vram,
)
from core.resources.factory import (
    InvalidResourceManagerError,
    ResourceManagerFactory,
    ResourceManagerFactoryError,
    ResourceProviderAlreadyRegisteredError,
    ResourceProviderNotRegisteredError,
)
from core.resources.ray_manager import (
    KNOWN_GPU_VRAM_GB,
    RESERVED_RAY_RESOURCE_KEYS,
    RayExecutionPlan,
    RayResourceAllocationError,
    RayResourceManager,
)


def register_builtin_resources() -> None:
    """幂等确保内置资源管理器已注册到 ResourceManagerFactory（支持清空注册表后恢复，T12）。"""
    if ResourceManagerFactory._registry.get("ray_serve") is not RayResourceManager:
        ResourceManagerFactory.register("ray_serve")(RayResourceManager)
    ResourceManagerFactory._builtins_loaded = True


__all__ = [
    "BaseResourceManager",
    "InvalidResourceManagerError",
    "KNOWN_GPU_VRAM_GB",
    "RESERVED_RAY_RESOURCE_KEYS",
    "RayExecutionPlan",
    "RayResourceAllocationError",
    "RayResourceManager",
    "ResourceExecutionContext",
    "ResourceManagerFactory",
    "ResourceManagerFactoryError",
    "ResourceProviderAlreadyRegisteredError",
    "ResourceProviderNotRegisteredError",
    "ResourceReleaseError",
    "ResourceState",
    "VALID_VRAM_REQUIREMENT_MODES",
    "normalize_vram_requirement_mode",
    "register_builtin_resources",
    "verify_visible_gpu_vram",
]
