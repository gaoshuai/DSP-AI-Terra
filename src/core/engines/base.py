"""推理引擎抽象基类与只读资源上下文契约（F07 / T05 / T06 / T17 / T18）。"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
import copy
from typing import Any, ClassVar, Dict, FrozenSet, Tuple, Union

from core.models.base import BaseAIModel
from core.resources.base import (
    BaseResourceManager,
    ResourceExecutionContext,
)
from core.types import ModelType


class EngineNotReadyError(RuntimeError):
    """推理引擎尚未加载就绪，或在输入预处理期间已停止/重启（F04）。"""


class BaseInferenceEngine(ABC):
    """推理引擎抽象基类。

    架构权限约束（F07）：
    - 引擎仅持有只读 `ResourceExecutionContext` 快照，绝不持有具备 `allocate()` / `release()`
      权限的 `BaseResourceManager` 引用；
    - 服务或运行时在完成资源分配后通过 `bind_execution_context()` 注入最新就绪上下文快照。
    """

    engine_name: ClassVar[str] = ""
    supported_model_types: ClassVar[Tuple[ModelType, ...]] = ()

    def __init__(
        self,
        model: BaseAIModel,
        execution_context: Union[ResourceExecutionContext, BaseResourceManager],
        runtime_params: Dict[str, Any],
    ) -> None:
        if isinstance(execution_context, BaseResourceManager):
            execution_context = execution_context.execution_context()
        if not isinstance(execution_context, ResourceExecutionContext):
            raise TypeError(
                "execution_context 必须是 ResourceExecutionContext 实例，"
                f"实际类型为 {type(execution_context).__name__}"
            )
        self.model = model
        self._execution_context: ResourceExecutionContext = execution_context
        self.runtime_params: Dict[str, Any] = copy.deepcopy(
            dict(runtime_params)
        )
        self._is_ready = False

    @property
    def execution_context(self) -> ResourceExecutionContext:
        """获取面向引擎的只读窄执行上下文（不含资源分配/释放控制权，F07）。"""
        return self._execution_context

    def bind_execution_context(
        self,
        execution_context: ResourceExecutionContext,
    ) -> None:
        """由上层 Runtime/Service 在分配或回收资源后注入新的只读上下文快照。"""
        if not isinstance(execution_context, ResourceExecutionContext):
            raise TypeError(
                "execution_context 必须是 ResourceExecutionContext 实例，"
                f"实际类型为 {type(execution_context).__name__}"
            )
        self._execution_context = execution_context

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def active_request_ids(self) -> FrozenSet[str]:
        return frozenset()

    def validate_runtime_params(self) -> None:
        """可选的构造期运行参数与硬件能力静态校验钩子（T14 / T18）。"""

    @abstractmethod
    async def load(self) -> None:
        """加载模型权重并初始化推理环境。"""
        ...

    async def warmup(self, timeout_seconds: float = 30.0) -> None:
        """可选的模型预热钩子（支持超时控制）。"""

    @abstractmethod
    async def infer(
        self,
        request: Dict[str, Any],
    ) -> Dict[str, Any]:
        """执行非流式推理。"""
        ...

    @abstractmethod
    def infer_stream(
        self,
        request: Dict[str, Any],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """执行流式推理（返回支持 aclose() 的异步生成器，T05）。"""
        ...

    async def abort(
        self,
        request_id: str,
    ) -> None:
        """可选的在途请求中止钩子（流式断连或卸载时触发）。"""

    @abstractmethod
    async def unload(self) -> None:
        """停止接单、中止在途请求、卸载模型并确认后端关闭（失败时不得吞错）。"""
        ...

    @abstractmethod
    async def health_check(self, timeout_seconds: float = 5.0) -> bool:
        """检查推理引擎真实健康状态（带超时控制）。"""
        ...
