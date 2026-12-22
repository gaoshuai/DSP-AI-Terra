"""单个 InferenceService 的计算资源管理抽象与执行上下文契约。"""

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from core.resources.device import normalize_vram_requirement_mode
from core.types import ResourceRequirement


class ResourceState(str, Enum):
    """计算资源分配生命周期状态枚举。"""

    CREATED = "CREATED"
    ALLOCATING = "ALLOCATING"
    ALLOCATED = "ALLOCATED"
    RELEASING = "RELEASING"
    RELEASED = "RELEASED"
    FAILED = "FAILED"


class ResourceReleaseError(RuntimeError):
    """底层计算资源释放提交失败或删除确认未完成。"""


@dataclass(frozen=True)
class ResourceExecutionContext:
    """暴露给推理引擎与运行时的只读窄资源执行上下文（隐藏资源生命周期写权限，F07 / F12）。"""

    resource_id: str
    provider_name: str
    requirement: ResourceRequirement
    is_ready: bool
    distributed_backend: Optional[str] = None
    bundle_count: int = 0
    placement_group_id: Optional[str] = None
    tensor_parallel_size: Optional[int] = None
    vram_requirement_mode: str = "per_gpu"
    scheduling_options: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseResourceManager(ABC):
    """单个 InferenceService 独占的资源管理对象。"""

    provider_name: str

    def __init__(
        self,
        resource_id: str,
        requirement: ResourceRequirement,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.resource_id = resource_id
        self.requirement = requirement.model_copy(deep=True)
        self.options: Dict[str, Any] = copy.deepcopy(dict(options or {}))
        self.state = ResourceState.CREATED
        self._last_error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self.state == ResourceState.ALLOCATED

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    @abstractmethod
    def native_handle(self) -> Any:
        """返回底层资源平台原生句柄。"""
        ...

    @abstractmethod
    def validate(self) -> None:
        """验证资源要求和 Provider 参数。"""
        ...

    @abstractmethod
    async def allocate(self) -> None:
        """申请并持有当前服务所需资源。"""
        ...

    @abstractmethod
    def execution_options(
        self,
        slot: int = -1,
    ) -> Dict[str, Any]:
        """返回 Engine/Runtime 创建计算 Worker 时使用的执行参数。"""
        ...

    def _resolved_vram_mode(self) -> str:
        raw_mode = self.options.get("vram_requirement_mode", "per_gpu")
        return normalize_vram_requirement_mode(str(raw_mode))

    def _resolved_tp_size(self) -> Optional[int]:
        if self.requirement.gpu_count <= 0:
            return None
        opt_tp = self.options.get("tensor_parallel_size")
        if opt_tp is not None:
            return int(opt_tp)
        return self.requirement.gpu_count

    def execution_context(self) -> ResourceExecutionContext:
        """返回面向 Engine/Runtime 的只读窄执行上下文快照。"""
        return ResourceExecutionContext(
            resource_id=self.resource_id,
            provider_name=self.provider_name,
            requirement=self.requirement.model_copy(deep=True),
            is_ready=self.is_ready,
            distributed_backend=None,
            bundle_count=max(1, self.requirement.gpu_count),
            placement_group_id=None,
            tensor_parallel_size=self._resolved_tp_size(),
            vram_requirement_mode=self._resolved_vram_mode(),
            scheduling_options={},
            metadata={
                "vram_mode_explicit": "vram_requirement_mode" in self.options,
                "tp_size_explicit": "tensor_parallel_size" in self.options,
            },
        )

    @abstractmethod
    async def health_check(self) -> bool:
        """检查当前服务持有的资源是否健康。"""
        ...

    @abstractmethod
    async def release(self) -> None:
        """释放并确认回收当前服务持有的全部计算资源。"""
        ...
