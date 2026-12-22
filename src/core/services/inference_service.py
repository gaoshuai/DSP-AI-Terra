"""统一推理服务实例（F01 / F04 / F05 / F06 / F07 / F09 / F12）。

InferenceService 持有并编排单个运行副本的：
- BaseAIModel（能力与多模态预处理契约）；
- BaseResourceManager（计算资源申请、确认与回收）；
- ServiceRuntime / RayActorServiceRuntime（本地进程内或绑定 Ray Placement Group 的远程执行载体）。
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
import contextlib
from dataclasses import dataclass
from enum import Enum
import logging
import time
from typing import Any, Dict, Optional, Union

from core.engines.base import BaseInferenceEngine, EngineNotReadyError
from core.engines.factory import EngineFactory
from core.models.base import BaseAIModel
from core.models.factory import ModelFactory
from core.resources.base import (
    BaseResourceManager,
    ResourceExecutionContext,
    ResourceState,
)
from core.resources.factory import ResourceManagerFactory
from core.resources.local_manager import LocalResourceManager
from core.services.config import InferenceServiceConfig
from core.services.errors import (
    InferenceServiceNotReadyError,
    InferenceServiceStartError,
    InferenceServiceStopError,
    InferenceServiceTerminatedError,
)
from core.services.runtime import RayActorServiceRuntime, ServiceRuntime
from core.types import ModelMetadata, ModelType, ResourceRequirement

logger = logging.getLogger("core.services.inference_service")


def build_object_detection_service_config(
    *,
    service_id: str,
    engine_name: str,
    weights: str,
    device: str = "cpu",
    execution_mode: str = "local",
    gpu_count: int | None = None,
    min_vram_gb: int | None = None,
    cpu_cores: float = 1,
    memory_gb: int = 1,
    placement_strategy: str = "PACK",
    allocation_timeout: float = 180,
    release_timeout: float = 45,
    drain_timeout: float = 45,
    cleanup_timeout: float = 45,
    allow_http_urls: bool = False,
    model_type: ModelType = ModelType.OBJECT_DETECTION,
    input_size: int = 256,
) -> InferenceServiceConfig:
    """Configure a single-replica image inference service on a local device or Ray."""
    if execution_mode not in {"local", "ray_actor"}:
        raise ValueError("Object detection execution mode must be local or ray_actor")
    use_ray = execution_mode == "ray_actor"
    gpu_count = int(device != "cpu") if gpu_count is None else gpu_count
    if gpu_count not in {0, 1}:
        raise ValueError("Object detection supports GPU_COUNT=0 or GPU_COUNT=1 per service")
    if use_ray:
        resource_provider = "ray_serve"
        resource_params = {
            "placement_strategy": placement_strategy,
            "coordinator_cpus": cpu_cores,
            "coordinator_owns_gpu": bool(gpu_count),
            "allocation_timeout_seconds": allocation_timeout,
            "release_timeout_seconds": release_timeout,
        }
    else:
        ResourceManagerFactory.register("local")(LocalResourceManager)
        resource_provider = "local"
        resource_params = {"device": device}

    return InferenceServiceConfig(
        service_id=service_id,
        tenant_id="default",
        model_metadata=ModelMetadata(
            model_id=service_id,
            name=service_id,
            version="default",
            model_type=model_type,
            source_uri=weights,
            supported_engines=[engine_name],
            resource_req=ResourceRequirement(
                gpu_count=gpu_count,
                min_vram_gb=gpu_count if min_vram_gb is None else min_vram_gb,
                cpu_cores=cpu_cores,
                memory_gb=memory_gb,
            ),
            extra_config={"allow_http_urls": allow_http_urls, "input_size": input_size},
        ),
        engine_name=engine_name,
        resource_provider=resource_provider,
        resource_params=resource_params,
        execution_mode=execution_mode,
        warmup_enabled=False,
        drain_timeout_seconds=drain_timeout,
        cleanup_timeout_seconds=cleanup_timeout,
    )


class InferenceServiceState(str, Enum):
    """单副本推理服务生命周期状态枚举。"""

    CREATED = "CREATED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"
    TERMINATED = "TERMINATED"


@dataclass(frozen=True)
class _CleanupStepOutcome:
    """单步受控清理结果（将清理动作是否成功与外部取消信号严格分离，F05）。"""

    succeeded: bool
    error: Optional[BaseException] = None
    cancel_exc: Optional[asyncio.CancelledError] = None


async def _wait_future_with_hard_deadline(
    fut: "asyncio.Future[Any]",
    timeout_seconds: float,
) -> bool:
    """使用独立事件等待任务完成，避免被吞掉取消信号的底层协程永久卡住 wait_for（F09）。"""
    if fut.done():
        return True
    if timeout_seconds <= 0:
        return fut.done()

    done_evt = asyncio.Event()
    fut.add_done_callback(lambda _: done_evt.set())
    if fut.done():
        return True

    try:
        await asyncio.wait_for(done_evt.wait(), timeout=timeout_seconds)
        return True
    except asyncio.TimeoutError:
        fut.add_done_callback(
            lambda f: f.exception() if not f.cancelled() else None
        )
        return fut.done()


class InferenceService:
    """一个完整、独立的推理服务实例。

    关键生命周期不变量（F01 / F04 / F05 / F06 / F07 / F09 / D04）：
    1. 构造阶段只做静态配置、兼容性与拓扑一致性校验，不分配 GPU 或加载权重。
    2. 启动阶段根据 `execution_mode` 与资源上下文自动绑定本地 `ServiceRuntime`
       或分布式 Placement Group `RayActorServiceRuntime`（F01）。
    3. 每次成功启动递增 `generation_id`；预处理期间服务停机或重启的旧代际请求在进入后端前被拒绝（F04）。
    4. 清理阶段严格分离“动作完成结果”与“调用者取消信号”：`unload` 一旦成功即使收到取消也必继续执行 `release`（F05）。
    5. `infer_stream()` 将流构造本身纳入 `try...finally`，杜绝同步校验异常泄漏 `_active_requests`（F06）。
    6. 启动失败回滚与停机清理共享同一硬超时保护机制，不可取消协程不会永久阻塞控制循环（F09）。
    """

    def __init__(self, config: InferenceServiceConfig) -> None:
        self._config = config.model_copy(deep=True)

        self._state = InferenceServiceState.CREATED
        self._terminated: bool = False
        self._last_error: Optional[str] = None
        self._lifecycle_lock = asyncio.Lock()
        self._generation_id: int = 0

        # 在途推理请求跟踪（用于优雅停机排空）
        self._active_requests: int = 0
        self._drain_event = asyncio.Event()
        self._drain_event.set()
        self._stream_cleanup_errors: list[str] = []

        # 构造期装配并完成静态契约校验（Engine 仅接收只读 ResourceExecutionContext 快照，F07）
        self._resource = self._create_resource()
        self._model = self._create_model()
        self._engine = self._create_engine(self._resource.execution_context())
        self._runtime: Optional[Union[ServiceRuntime, RayActorServiceRuntime]] = None
        self._engine_needs_unload: bool = False
        # 按步骤登记超时尚未退出的孤儿清理任务，确保重试时复用而非并发启动第二个清理任务
        self._inflight_cleanup_tasks: Dict[str, asyncio.Task[Any]] = {}

    @property
    def service_id(self) -> str:
        return self._config.service_id

    @property
    def tenant_id(self) -> str:
        return self._config.tenant_id

    @property
    def config(self) -> InferenceServiceConfig:
        return self._config.model_copy(deep=True)

    @property
    def state(self) -> InferenceServiceState:
        return self._state

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def is_terminated(self) -> bool:
        return self._terminated

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def stream_cleanup_errors(self) -> list[str]:
        return list(self._stream_cleanup_errors)

    @property
    def resource(self) -> BaseResourceManager:
        return self._resource

    @property
    def model(self) -> BaseAIModel:
        return self._model

    @property
    def engine(self) -> BaseInferenceEngine:
        return self._engine

    @property
    def runtime(self) -> Optional[Union[ServiceRuntime, RayActorServiceRuntime]]:
        return self._runtime

    @property
    def is_ready(self) -> bool:
        runtime_ready = (
            self._runtime.is_ready
            if self._runtime is not None
            else self._engine.is_ready
        )
        return (
            not self._terminated
            and self._state == InferenceServiceState.RUNNING
            and self._resource.is_ready
            and runtime_ready
        )

    def runtime_metadata(self) -> Dict[str, Any]:
        """返回当前运行载体的节点、进程、Actor ID、Placement Group 与设备拓扑信息（F01）。"""
        if self._runtime is None:
            return {"mode": "uninitialized", "generation_id": self._generation_id}
        meta = self._runtime.runtime_metadata()
        meta["generation_id"] = self._generation_id
        return meta

    def mark_terminated(self) -> None:
        """同步标记删除墓碑，阻止排队中的启动操作复活该实例（T02）。"""
        self._terminated = True

    def _should_use_ray_actor(self, ctx: ResourceExecutionContext) -> bool:
        mode = self._config.execution_mode
        if mode == "local":
            return False
        if mode == "ray_actor":
            return True
        return (
            ctx.provider_name == "ray_serve"
            and "scheduling_strategy" in ctx.scheduling_options
        )

    def _build_runtime(
        self,
        ctx: ResourceExecutionContext,
    ) -> Union[ServiceRuntime, RayActorServiceRuntime]:
        if self._should_use_ray_actor(ctx):
            return RayActorServiceRuntime(
                model_metadata=self._config.model_metadata,
                engine_name=self._config.engine_name,
                engine_params=dict(self._config.engine_params),
                execution_context=ctx,
                model_class=type(self._model),
                engine_class=type(self._engine),
            )

        self._engine.bind_execution_context(ctx)
        return ServiceRuntime(
            model=self._model,
            engine=self._engine,
            execution_context=ctx,
        )

    async def start(self) -> None:
        """分配资源、绑定执行载体、加载模型并启动服务（具备进程内幂等性与自愈前强制清理）。"""
        async with self._lifecycle_lock:
            await self._start_locked()

    async def _start_locked(self) -> None:
        if self._terminated or self._state == InferenceServiceState.TERMINATED:
            raise InferenceServiceTerminatedError(
                f"InferenceService 已被永久终止，禁止重新启动：service_id={self.service_id}",
                service_id=self.service_id,
                error_code="SERVICE_TERMINATED",
            )

        if self._state == InferenceServiceState.RUNNING:
            if await self._components_healthy():
                return
            logger.warning(
                "InferenceService health check failed while RUNNING; "
                "draining and cleaning up before restart: service_id=%s",
                self.service_id,
            )
            await self._stop_locked(permanent=False)
        elif self._needs_prior_cleanup():
            logger.warning(
                "InferenceService has uncleaned state before start; "
                "running cleanup first: service_id=%s state=%s",
                self.service_id,
                self._state.value,
            )
            await self._stop_locked(permanent=False)

        if self._state == InferenceServiceState.STARTING:
            return

        self._state = InferenceServiceState.STARTING
        self._last_error = None

        try:
            await self._resource.allocate()
            allocated_ctx = self._resource.execution_context()
            self._engine.bind_execution_context(allocated_ctx)

            self._engine_needs_unload = True
            self._runtime = self._build_runtime(allocated_ctx)
            await self._runtime.start(warmup_enabled=self._config.warmup_enabled)

            if not await self._components_healthy():
                raise RuntimeError("Runtime 或 ResourceManager 未通过启动健康检查")

            self._generation_id += 1
            self._state = InferenceServiceState.RUNNING
            logger.info(
                "InferenceService started: service_id=%s engine=%s resource=%s mode=%s generation=%d",
                self.service_id,
                self._config.engine_name,
                self._config.resource_provider,
                self.runtime_metadata().get("mode"),
                self._generation_id,
            )

        except BaseException as exc:
            cleanup_err = await self._cleanup_after_start_failure()

            self._state = InferenceServiceState.FAILED
            err_msg = f"{type(exc).__name__}: {exc}"
            if cleanup_err is not None:
                err_msg = f"{err_msg}; rollback cleanup failed: {cleanup_err}"
            self._last_error = err_msg

            logger.error(
                "InferenceService start failed: service_id=%s err=%s",
                self.service_id,
                self._last_error,
            )

            if isinstance(exc, asyncio.CancelledError):
                raise

            raise InferenceServiceStartError(
                "InferenceService 启动失败："
                f"service_id={self.service_id}, "
                f"model={self._config.model_metadata.name}, "
                f"engine={self._config.engine_name}, "
                f"resource={self._config.resource_provider}",
                service_id=self.service_id,
                error_code="SERVICE_START_FAILED",
            ) from exc

    async def infer(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        """执行非流式推理（绑定准入代际并拦截预处理期间停机/重启，F04）。"""
        entry_gen, active_runtime = self._acquire_request_slot()
        try:
            if self._generation_id != entry_gen:
                raise InferenceServiceNotReadyError(
                    f"InferenceService 实例代际已变更，拒绝执行旧请求：service_id={self.service_id}",
                    service_id=self.service_id,
                    error_code="SERVICE_GENERATION_MISMATCH",
                )
            return await active_runtime.infer(dict(request))
        except EngineNotReadyError as exc:
            raise InferenceServiceNotReadyError(
                f"Service stopped during input preprocessing: service_id={self.service_id}",
                service_id=self.service_id,
                error_code="SERVICE_STOPPED_DURING_PREPROCESSING",
            ) from exc
        finally:
            self._release_request_slot()

    async def infer_stream(
        self,
        request: Mapping[str, Any],
    ) -> AsyncIterator[Dict[str, Any]]:
        """执行流式推理（流构造本身纳入 try/finally 防止同步异常泄漏请求槽，F04 / F06）。"""
        entry_gen, active_runtime = self._acquire_request_slot()
        try:
            if self._generation_id != entry_gen:
                raise InferenceServiceNotReadyError(
                    f"InferenceService 实例代际已变更，拒绝执行旧流式请求：service_id={self.service_id}",
                    service_id=self.service_id,
                    error_code="SERVICE_GENERATION_MISMATCH",
                )
            inner_stream = active_runtime.infer_stream(dict(request))
            aclose_fn = getattr(inner_stream, "aclose", None)
            if callable(aclose_fn):
                async with contextlib.aclosing(inner_stream) as guarded_stream:
                    async for chunk in guarded_stream:
                        yield chunk
            else:
                async for chunk in inner_stream:
                    yield chunk
        except EngineNotReadyError as exc:
            raise InferenceServiceNotReadyError(
                f"Service stopped during input preprocessing: service_id={self.service_id}",
                service_id=self.service_id,
                error_code="SERVICE_STOPPED_DURING_PREPROCESSING",
            ) from exc
        except BaseException as exc:
            if not isinstance(exc, (GeneratorExit, asyncio.CancelledError)):
                self._stream_cleanup_errors.append(
                    f"{type(exc).__name__}: {exc}"
                )
            raise
        finally:
            # 无论同步构造抛错、异步生成报错还是外层提前 aclose()，均可靠释放活动请求槽（F06）
            self._release_request_slot()

    async def health_check(self) -> bool:
        """检查服务整体健康状态。"""
        if self._terminated or self._state != InferenceServiceState.RUNNING:
            return False

        return await self._components_healthy()

    async def stop(self, *, permanent: bool = False) -> None:
        """排空在途请求，停止 Runtime/Engine，确认退出后再释放计算资源。"""
        if permanent:
            self._terminated = True

        async with self._lifecycle_lock:
            await self._stop_locked(permanent=permanent)

    async def _stop_runtime_or_engine(self) -> None:
        if self._runtime is not None:
            await self._runtime.stop()
            self._runtime = None
            self._engine_needs_unload = False
        elif self._engine_needs_unload or self._engine.is_ready:
            await self._engine.unload()
            self._engine_needs_unload = False

    async def _stop_locked(self, *, permanent: bool) -> None:
        if permanent:
            self._terminated = True

        if (
            self._state
            in {
                InferenceServiceState.CREATED,
                InferenceServiceState.STOPPED,
                InferenceServiceState.TERMINATED,
            }
            and not self._needs_prior_cleanup()
        ):
            self._state = (
                InferenceServiceState.TERMINATED
                if self._terminated
                else InferenceServiceState.STOPPED
            )
            self._last_error = None
            return

        # 立即切为 STOPPING，拒绝所有新推理请求准入
        self._state = InferenceServiceState.STOPPING
        cancel_exc: Optional[asyncio.CancelledError] = None

        # 1. 等待在途请求排空；若排空期间被取消，记录取消并继续受控清理（T04）
        if self._active_requests > 0:
            try:
                await asyncio.wait_for(
                    self._drain_event.wait(),
                    timeout=self._config.drain_timeout_seconds,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "InferenceService drain timeout reached: "
                    "service_id=%s remaining_requests=%d",
                    self.service_id,
                    self._active_requests,
                )
            except asyncio.CancelledError as exc:
                cancel_exc = exc
                logger.warning(
                    "InferenceService stop cancelled during drain; "
                    "proceeding with bounded cleanup: service_id=%s",
                    self.service_id,
                )

        # 2. 受控执行卸载与资源释放（F05：即使调用者取消，只要 unload 成功就必须继续执行 release）
        cleanup_error: Optional[BaseException] = None

        unload_outcome = await self._run_cleanup_step("unload", self._stop_runtime_or_engine)
        if unload_outcome.cancel_exc is not None and cancel_exc is None:
            cancel_exc = unload_outcome.cancel_exc

        if unload_outcome.succeeded:
            release_outcome = await self._run_cleanup_step("release", self._resource.release)
            if release_outcome.cancel_exc is not None and cancel_exc is None:
                cancel_exc = release_outcome.cancel_exc
            if release_outcome.succeeded:
                self._engine.bind_execution_context(self._resource.execution_context())
            else:
                cleanup_error = release_outcome.error
                logger.error(
                    "Resource release failed: service_id=%s err=%s",
                    self.service_id,
                    cleanup_error,
                )
        else:
            cleanup_error = unload_outcome.error
            logger.error(
                "Runtime/Engine unload failed; skipping unconditional resource.release() "
                "to preserve handle for retry (D04): service_id=%s err=%s",
                self.service_id,
                cleanup_error,
            )

        if cleanup_error is not None:
            self._state = InferenceServiceState.FAILED
            self._last_error = (
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )
            if cancel_exc is not None:
                raise cancel_exc
            raise InferenceServiceStopError(
                f"InferenceService 停止失败：service_id={self.service_id}",
                service_id=self.service_id,
                error_code="SERVICE_STOP_FAILED",
            ) from cleanup_error

        self._state = (
            InferenceServiceState.TERMINATED
            if self._terminated
            else InferenceServiceState.STOPPED
        )
        self._last_error = None
        logger.info(
            "InferenceService stopped cleanly: service_id=%s final_state=%s",
            self.service_id,
            self._state.value,
        )

        # 全部清理动作完成并提交终态后，再向调用者传播挂起的取消信号（F05 / T04）
        if cancel_exc is not None:
            raise cancel_exc

    async def restart(self) -> None:
        """在单次生命周期锁内原子执行停止并重新启动服务（T02 / F02）。"""
        async with self._lifecycle_lock:
            if self._terminated or self._state == InferenceServiceState.TERMINATED:
                raise InferenceServiceTerminatedError(
                    f"InferenceService 已被永久终止，禁止重启：service_id={self.service_id}",
                    service_id=self.service_id,
                    error_code="SERVICE_TERMINATED",
                )
            await self._stop_locked(permanent=False)
            await self._start_locked()

    def _effective_cleanup_timeout(self) -> float:
        if self._config.cleanup_timeout_seconds is not None:
            return float(self._config.cleanup_timeout_seconds)
        return max(5.0, float(self._config.drain_timeout_seconds))

    async def _run_cleanup_step(
        self,
        step_name: str,
        coro_factory: Callable[[], Any],
    ) -> _CleanupStepOutcome:
        """硬截止保护单个清理步骤；复用未退出旧任务以杜绝超时任务与重试并发并存（F05 / F09）。"""
        existing = self._inflight_cleanup_tasks.get(step_name)
        if existing is not None and not existing.done():
            task = existing
        else:
            if existing is not None and existing.done():
                self._inflight_cleanup_tasks.pop(step_name, None)
                if not existing.cancelled() and existing.exception() is None:
                    return _CleanupStepOutcome(
                        succeeded=True,
                        error=None,
                        cancel_exc=None,
                    )
            task = asyncio.ensure_future(coro_factory())
            self._inflight_cleanup_tasks[step_name] = task

        cleanup_timeout = self._effective_cleanup_timeout()
        grace_timeout = float(self._config.abort_grace_timeout_seconds)
        deadline = time.monotonic() + cleanup_timeout
        first_cancel: Optional[asyncio.CancelledError] = None

        while not task.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                task.cancel()
                await _wait_future_with_hard_deadline(task, grace_timeout)
                if task.done() and self._inflight_cleanup_tasks.get(step_name) is task:
                    self._inflight_cleanup_tasks.pop(step_name, None)
                return _CleanupStepOutcome(
                    succeeded=False,
                    error=TimeoutError(
                        f"清理步骤超时 ({cleanup_timeout}s): service_id={self.service_id}"
                    ),
                    cancel_exc=first_cancel,
                )

            try:
                finished = await _wait_future_with_hard_deadline(task, remaining)
                if not finished:
                    task.cancel()
                    await _wait_future_with_hard_deadline(task, grace_timeout)
                    if task.done() and self._inflight_cleanup_tasks.get(step_name) is task:
                        self._inflight_cleanup_tasks.pop(step_name, None)
                    return _CleanupStepOutcome(
                        succeeded=False,
                        error=TimeoutError(
                            f"清理步骤超时 ({cleanup_timeout}s): service_id={self.service_id}"
                        ),
                        cancel_exc=first_cancel,
                    )
            except asyncio.CancelledError as exc:
                if first_cancel is None:
                    first_cancel = exc
                else:
                    task.cancel()
                    await _wait_future_with_hard_deadline(task, grace_timeout)
                    if task.done() and self._inflight_cleanup_tasks.get(step_name) is task:
                        self._inflight_cleanup_tasks.pop(step_name, None)
                    return _CleanupStepOutcome(
                        succeeded=False,
                        error=exc,
                        cancel_exc=first_cancel,
                    )

        if self._inflight_cleanup_tasks.get(step_name) is task:
            self._inflight_cleanup_tasks.pop(step_name, None)

        if task.cancelled():
            cancel_err = asyncio.CancelledError()
            return _CleanupStepOutcome(
                succeeded=False,
                error=cancel_err,
                cancel_exc=first_cancel,
            )

        step_exc = task.exception()
        if step_exc is not None:
            return _CleanupStepOutcome(
                succeeded=False,
                error=step_exc,
                cancel_exc=first_cancel,
            )

        return _CleanupStepOutcome(
            succeeded=True,
            error=None,
            cancel_exc=first_cancel,
        )

    async def _cleanup_after_start_failure(self) -> Optional[BaseException]:
        """启动失败有界回滚：复用 `_run_cleanup_step` 硬超时保护，仅当卸载确认成功时释放资源（D04 / F09）。"""
        unload_outcome = await self._run_cleanup_step("unload", self._stop_runtime_or_engine)
        if not unload_outcome.succeeded:
            logger.error(
                "Start rollback unload failed; resource retained for retry: "
                "service_id=%s err=%s",
                self.service_id,
                unload_outcome.error,
            )
            return unload_outcome.error

        release_outcome = await self._run_cleanup_step("release", self._resource.release)
        if release_outcome.succeeded:
            self._engine.bind_execution_context(self._resource.execution_context())
            return None

        logger.error(
            "Start rollback resource.release() failed: service_id=%s err=%s",
            self.service_id,
            release_outcome.error,
        )
        return release_outcome.error

    def _needs_prior_cleanup(self) -> bool:
        """判断当前是否存在尚未确认清理的运行载体、在途孤儿清理任务、引擎或资源句柄。"""
        if any(not t.done() for t in self._inflight_cleanup_tasks.values()):
            return True
        if self._runtime is not None and self._runtime.has_uncleaned_state:
            return True
        if self._engine_needs_unload or self._engine.is_ready:
            return True
        if self._resource.native_handle is not None:
            return True
        if self._resource.state not in {
            ResourceState.CREATED,
            ResourceState.RELEASED,
        }:
            return True
        return False

    def _create_resource(self) -> BaseResourceManager:
        return ResourceManagerFactory.create(
            provider_name=self._config.resource_provider,
            resource_id=self.service_id,
            requirement=self._config.effective_resource_requirement(),
            options=self._config.effective_resource_options(),
        )

    def _create_model(self) -> BaseAIModel:
        return ModelFactory.create(
            self._config.model_metadata.model_copy(deep=True)
        )

    def _create_engine(
        self,
        execution_context: ResourceExecutionContext,
    ) -> BaseInferenceEngine:
        return EngineFactory.create(
            engine_name=self._config.engine_name,
            model=self._model,
            execution_context=execution_context,
            runtime_params=dict(self._config.engine_params),
        )

    def _ensure_ready(self) -> None:
        if not self.is_ready or self._runtime is None:
            raise InferenceServiceNotReadyError(
                "InferenceService 尚未就绪："
                f"service_id={self.service_id}, state={self._state.value}",
                service_id=self.service_id,
                error_code="SERVICE_NOT_READY",
            )

    def _acquire_request_slot(
        self,
    ) -> tuple[int, Union[ServiceRuntime, RayActorServiceRuntime]]:
        self._ensure_ready()
        assert self._runtime is not None
        self._active_requests += 1
        self._drain_event.clear()
        return self._generation_id, self._runtime

    def _release_request_slot(self) -> None:
        self._active_requests = max(0, self._active_requests - 1)
        if self._active_requests == 0:
            self._drain_event.set()

    async def _components_healthy(self) -> bool:
        try:
            resource_healthy = await self._resource.health_check()
            if not resource_healthy:
                logger.warning(
                    "InferenceService health check failed at ResourceManager: service_id=%s resource_state=%s",
                    self.service_id,
                    self._resource.state.value,
                )
                return False
            if self._runtime is not None:
                runtime_healthy = bool(await self._runtime.health_check())
                if not runtime_healthy:
                    logger.warning(
                        "InferenceService health check failed at Runtime: service_id=%s",
                        self.service_id,
                    )
                return runtime_healthy
            engine_healthy = bool(await self._engine.health_check())
            if not engine_healthy:
                logger.warning(
                    "InferenceService health check failed at Engine: service_id=%s",
                    self.service_id,
                )
            return engine_healthy
        except Exception as exc:
            logger.warning(
                "InferenceService health check raised exception: service_id=%s err=%s",
                self.service_id,
                exc,
            )
            return False
