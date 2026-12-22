"""单副本执行运行时载体与分布式 Ray Placement Group Actor 适配器（F01 / F07 / T15 / D05）。

职责说明：
- `ServiceRuntime`：进程内单副本执行载体（适用于本地模式或在远程 Ray Actor 进程内部驱动引擎）；
- `RayActorServiceRuntime`：分布式远程执行载体，将模型与引擎真正部署到已分配 Ray Placement Group
  绑定的远程 Actor 中运行，支持跨进程异步流式输出、断连取消透传（abort）与销毁确认；
- `verify_visible_gpu_vram` 已下沉至 `core.resources.device`，此处仅保留兼容重导出以防破坏旧导入。
"""

import asyncio
from collections.abc import AsyncGenerator
import contextlib
import copy
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
import uuid

from core.engines.base import BaseInferenceEngine, EngineNotReadyError
from core.models.base import BaseAIModel
from core.resources.base import ResourceExecutionContext
from core.resources.device import verify_visible_gpu_vram
from core.types import ModelMetadata

logger = logging.getLogger("core.services.runtime")


def _src_root_path() -> str:
    """定位 `src` 根目录绝对路径，确保未安装 editable 包时 Ray Worker 子进程也能导入 `core.*`。"""
    return str(Path(__file__).resolve().parents[2])


def build_ray_coordinator_actor_options(
    execution_context: ResourceExecutionContext,
) -> Dict[str, Any]:
    """根据窄执行上下文构建 Ray Coordinator Actor 启动选项（D05 / F01）。

    Bind the actor to bundle zero. Engines with child GPU workers leave
    coordinator_gpus at zero.
    """
    plan = execution_context.metadata.get("execution_plan")
    if plan is None:
        raise ValueError(
            f"执行上下文缺少 RayExecutionPlan：resource_id={execution_context.resource_id}"
        )
    if not execution_context.is_ready or "scheduling_strategy" not in execution_context.scheduling_options:
        raise RuntimeError(
            f"Ray 执行上下文尚未就绪，无法构建绑定 PG 的 Actor 选项：resource_id={execution_context.resource_id}"
        )

    return {
        "num_cpus": plan.coordinator_cpus,
        "num_gpus": plan.coordinator_gpus,
        "scheduling_strategy": execution_context.scheduling_options["scheduling_strategy"],
    }


def _sanitize_context_for_worker(
    execution_context: ResourceExecutionContext,
    *,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> ResourceExecutionContext:
    """剥离不可跨进程传递或仅控制面使用的句柄，生成面向远程 Worker 内部引擎的纯净只读上下文。"""
    clean_meta = {
        k: v
        for k, v in execution_context.metadata.items()
        if k != "placement_group"
    }
    if extra_metadata:
        clean_meta.update(extra_metadata)

    return ResourceExecutionContext(
        resource_id=execution_context.resource_id,
        provider_name=execution_context.provider_name,
        requirement=execution_context.requirement.model_copy(deep=True),
        is_ready=execution_context.is_ready,
        distributed_backend=execution_context.distributed_backend,
        bundle_count=execution_context.bundle_count,
        placement_group_id=execution_context.placement_group_id,
        tensor_parallel_size=execution_context.tensor_parallel_size,
        vram_requirement_mode=execution_context.vram_requirement_mode,
        scheduling_options={},
        metadata=clean_meta,
    )


class ServiceRuntime:
    """数据面单副本进程内运行时载体（T15 / D05 / F01）。

    将模型、引擎与只读 `ResourceExecutionContext` 封装为最小可执行单元，
    既可在本地模式直接运行，也可在远程 Ray Actor 进程内部承载实际引擎生命周期。
    """

    def __init__(
        self,
        *,
        model: BaseAIModel,
        engine: BaseInferenceEngine,
        execution_context: ResourceExecutionContext,
    ) -> None:
        self._model = model
        self._engine = engine
        self._execution_context = execution_context
        self._engine.bind_execution_context(execution_context)
        self._unloaded_cleanly: bool = True

    @property
    def execution_context(self) -> ResourceExecutionContext:
        return self._execution_context

    @property
    def is_ready(self) -> bool:
        return self._engine.is_ready

    @property
    def has_uncleaned_state(self) -> bool:
        return self._engine.is_ready or not self._unloaded_cleanly

    def runtime_metadata(self) -> Dict[str, Any]:
        return {
            "mode": "local",
            "pid": os.getpid(),
            "placement_group_id": self._execution_context.placement_group_id,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    async def start(self, *, warmup_enabled: bool = True) -> Dict[str, Any]:
        self._engine.bind_execution_context(self._execution_context)
        self._unloaded_cleanly = False
        await self._engine.load()
        if warmup_enabled:
            await self._engine.warmup()
        return self.runtime_metadata()

    async def infer(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return await self._engine.infer(request)

    def infer_stream(
        self,
        request: Dict[str, Any],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        return self._engine.infer_stream(request)

    async def health_check(self) -> bool:
        return await self._engine.health_check()

    async def stop(self) -> None:
        await self._engine.unload()
        self._unloaded_cleanly = True


def _create_ray_runtime_actor_class(ray_mod: Any) -> Any:
    """动态构造零外部模块闭包引用的自举式 Ray Actor 类，确保远程分布式节点可靠反序列化（F01）。"""

    @ray_mod.remote
    class _DistributedServiceRuntimeActor:
        def __init__(
            self,
            src_path: str,
            model_metadata_dump: dict,
            engine_name: str,
            engine_params: dict,
            worker_context_kwargs: dict,
            bundle_vram_gib: object = None,
            custom_model_cls: object = None,
            custom_engine_cls: object = None,
        ) -> None:
            import copy as _copy
            import os as _os
            import sys as _sys

            if src_path and src_path not in _sys.path:
                _sys.path.insert(0, src_path)

            from core.engines.factory import EngineFactory
            from core.models.factory import ModelFactory
            from core.resources.base import ResourceExecutionContext as _Ctx
            from core.services.runtime import ServiceRuntime as _LocalRuntime
            from core.types import ModelMetadata as _Meta
            from core.types import ResourceRequirement as _Req

            meta = _Meta(**model_metadata_dump)
            req = _Req(**worker_context_kwargs["requirement"])
            ctx = _Ctx(
                resource_id=worker_context_kwargs["resource_id"],
                provider_name=worker_context_kwargs["provider_name"],
                requirement=req,
                is_ready=worker_context_kwargs["is_ready"],
                distributed_backend=worker_context_kwargs["distributed_backend"],
                bundle_count=worker_context_kwargs["bundle_count"],
                placement_group_id=worker_context_kwargs["placement_group_id"],
                tensor_parallel_size=worker_context_kwargs["tensor_parallel_size"],
                vram_requirement_mode=worker_context_kwargs["vram_requirement_mode"],
                scheduling_options={},
                metadata=dict(worker_context_kwargs["metadata"]),
            )

            if (
                custom_model_cls is not None
                and ModelFactory._registry.get(meta.model_type) is None
            ):
                ModelFactory.register(meta.model_type)(custom_model_cls)  # type: ignore[arg-type]
            model = (
                custom_model_cls(meta.model_copy(deep=True))  # type: ignore[misc]
                if custom_model_cls is not None
                else ModelFactory.create(meta)
            )
            model.validate_metadata()

            normalized_eng = engine_name.strip().lower()
            if (
                custom_engine_cls is not None
                and EngineFactory._registry.get(normalized_eng) is None
            ):
                supported = getattr(
                    custom_engine_cls,
                    "supported_model_types",
                    (meta.model_type,),
                ) or (meta.model_type,)
                EngineFactory.register(normalized_eng, supported)(custom_engine_cls)  # type: ignore[arg-type]

            if normalized_eng == "vllm" and bundle_vram_gib is not None:
                from core.engines.vllm_engine import VLLMEngine

                captured_vrams = list(bundle_vram_gib)  # type: ignore[call-overload]
                engine = VLLMEngine(
                    model=model,
                    execution_context=ctx,
                    runtime_params=_copy.deepcopy(dict(engine_params)),
                    device_vram_inspector=lambda: list(captured_vrams),
                )
                engine.validate_runtime_params()
            else:
                engine = EngineFactory.create(
                    engine_name=normalized_eng,
                    model=model,
                    execution_context=ctx,
                    runtime_params=_copy.deepcopy(dict(engine_params)),
                )

            self._runtime = _LocalRuntime(
                model=model,
                engine=engine,
                execution_context=ctx,
            )
            self._streams: dict = {}
            self._cancelled_streams: set = set()
            self._cancelled_stream_order: list = []
            self._pid = _os.getpid()

        def _collect_actor_topology(self) -> dict:
            import os as _os
            import ray as _ray

            rt_ctx = _ray.get_runtime_context()
            actor_id_obj = getattr(rt_ctx, "get_actor_id", lambda: None)()
            node_id_obj = getattr(rt_ctx, "get_node_id", lambda: None)()
            pg_id_obj = getattr(rt_ctx, "get_placement_group_id", lambda: None)()
            return {
                "mode": "ray_actor",
                "pid": self._pid,
                "actor_id": str(actor_id_obj) if actor_id_obj else None,
                "node_id": str(node_id_obj) if node_id_obj else None,
                "placement_group_id": (
                    str(pg_id_obj)
                    if pg_id_obj
                    else self._runtime.execution_context.placement_group_id
                ),
                "coordinator_bundle_index": self._runtime.execution_context.metadata.get(
                    "coordinator_bundle_index", 0
                ),
                "cuda_visible_devices": _os.environ.get("CUDA_VISIBLE_DEVICES"),
                "bundle_topology": self._runtime.execution_context.metadata.get(
                    "bundle_topology", []
                ),
            }

        async def start(self, warmup_enabled: bool = True) -> dict:
            await self._runtime.start(warmup_enabled=warmup_enabled)
            return self._collect_actor_topology()

        async def get_metadata(self) -> dict:
            return self._collect_actor_topology()

        async def infer(self, request: dict) -> dict:
            return await self._runtime.infer(request)

        async def open_stream(self, stream_id: str, request: dict) -> None:
            gen = self._runtime.infer_stream(request)
            if stream_id in self._cancelled_streams:
                self._cancelled_streams.discard(stream_id)
                await gen.aclose()
                return
            self._streams[stream_id] = {
                "generator": gen,
                "next_task": None,
                "closed": False,
            }

        async def next_stream_chunk(self, stream_id: str) -> tuple:
            import asyncio as _asyncio
            import contextlib as _contextlib

            state = self._streams.get(stream_id)
            if state is None or state["closed"]:
                return True, None

            gen = state["generator"]
            task = _asyncio.create_task(gen.__anext__())
            state["next_task"] = task
            try:
                chunk = await task
                return False, chunk
            except StopAsyncIteration:
                state["closed"] = True
                self._streams.pop(stream_id, None)
                return True, None
            except BaseException:
                state["closed"] = True
                self._streams.pop(stream_id, None)
                with _contextlib.suppress(Exception):
                    await gen.aclose()
                raise
            finally:
                if state.get("next_task") is task:
                    state["next_task"] = None

        async def close_stream(self, stream_id: str) -> None:
            import contextlib as _contextlib

            state = self._streams.pop(stream_id, None)
            if state is None:
                # 防止并发 close_stream 先于 open_stream 到达导致的乱序孤儿流泄漏
                if stream_id not in self._cancelled_streams:
                    self._cancelled_streams.add(stream_id)
                    self._cancelled_stream_order.append(stream_id)
                    if len(self._cancelled_stream_order) > 2048:
                        oldest = self._cancelled_stream_order.pop(0)
                        self._cancelled_streams.discard(oldest)
                return
            if state["closed"]:
                return
            state["closed"] = True
            next_task = state.get("next_task")
            if next_task is not None and not next_task.done():
                next_task.cancel()
                with _contextlib.suppress(BaseException):
                    await next_task
            await state["generator"].aclose()

        async def health_check(self) -> bool:
            return await self._runtime.health_check()

        async def stop(self) -> None:
            import contextlib as _contextlib

            for sid in list(self._streams.keys()):
                with _contextlib.suppress(Exception):
                    await self.close_stream(sid)
            await self._runtime.stop()

    return _DistributedServiceRuntimeActor


async def _probe_placement_group_bundles(
    ray_mod: Any,
    execution_context: ResourceExecutionContext,
) -> Tuple[List[Dict[str, Any]], Optional[List[float]]]:
    """在已分配的 Ray Placement Group 各计算 Bundle 上探测真实节点、可见 GPU 与物理显存（F01 / D08）。

    探测任务极短生命周期执行后立即归还 GPU 配额，供后续引擎 TP Worker 独占绑定。
    """
    pg = execution_context.scheduling_options.get("placement_group")
    plan = execution_context.metadata.get("execution_plan")
    if pg is None or plan is None or execution_context.requirement.gpu_count <= 0:
        return [], None

    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    @ray_mod.remote(num_cpus=0, num_gpus=1)
    def _inspect_bundle_slot(bundle_idx: int) -> Dict[str, Any]:
        import os as _os

        rt_ctx = ray_mod.get_runtime_context()
        node_id = getattr(rt_ctx, "get_node_id", lambda: None)()
        gpu_ids = ray_mod.get_gpu_ids()
        cuda_env = _os.environ.get("CUDA_VISIBLE_DEVICES", "")

        vram_gib: Optional[float] = None
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                vram_gib = (
                    torch.cuda.get_device_properties(0).total_memory / float(1024**3)
                )
        except Exception:
            vram_gib = None

        return {
            "bundle_index": bundle_idx,
            "node_id": str(node_id) if node_id else None,
            "ray_gpu_ids": list(gpu_ids),
            "cuda_visible_devices": cuda_env,
            "vram_gib": vram_gib,
        }

    refs = [
        _inspect_bundle_slot.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=slot_idx,
            )
        ).remote(slot_idx)
        for slot_idx in plan.worker_bundle_indices
    ]

    records: List[Dict[str, Any]] = await asyncio.gather(*refs)
    if records and all(r.get("vram_gib") is not None for r in records):
        vrams: Optional[List[float]] = [float(r["vram_gib"]) for r in records]
    else:
        vrams = None
    return records, vrams


class RayActorServiceRuntime:
    """绑定 Ray Placement Group 的远程 Actor 运行时载体（Task 1.1 / F01）。"""

    def __init__(
        self,
        *,
        model_metadata: ModelMetadata,
        engine_name: str,
        engine_params: Dict[str, Any],
        execution_context: ResourceExecutionContext,
        model_class: Optional[Type[BaseAIModel]] = None,
        engine_class: Optional[Type[BaseInferenceEngine]] = None,
    ) -> None:
        self._model_metadata = model_metadata.model_copy(deep=True)
        self._engine_name = engine_name.strip().lower()
        self._engine_params = copy.deepcopy(dict(engine_params))
        self._execution_context = execution_context
        self._model_class = model_class
        self._engine_class = engine_class

        self._actor: Any = None
        self._is_ready: bool = False
        self._metadata: Dict[str, Any] = {}

    @property
    def execution_context(self) -> ResourceExecutionContext:
        return self._execution_context

    @property
    def actor_handle(self) -> Any:
        return self._actor

    @property
    def is_ready(self) -> bool:
        return self._is_ready and self._actor is not None

    @property
    def has_uncleaned_state(self) -> bool:
        return self._actor is not None

    def runtime_metadata(self) -> Dict[str, Any]:
        return copy.deepcopy(self._metadata)

    async def start(self, *, warmup_enabled: bool = True) -> Dict[str, Any]:
        import ray

        if not ray.is_initialized():
            raise RuntimeError("Ray 尚未初始化，无法启动 RayActorServiceRuntime")

        actor_opts = build_ray_coordinator_actor_options(self._execution_context)
        actor_opts["max_concurrency"] = int(
            self._execution_context.metadata.get("actor_max_concurrency", 256)
        )
        actor_opts["name"] = (
            f"dsp-runtime-{self._execution_context.resource_id}-{uuid.uuid4().hex[:8]}"
        )

        bundle_records, bundle_vrams = await _probe_placement_group_bundles(
            ray,
            self._execution_context,
        )

        worker_ctx = _sanitize_context_for_worker(
            self._execution_context,
            extra_metadata={"bundle_topology": bundle_records},
        )
        worker_ctx_kwargs = {
            "resource_id": worker_ctx.resource_id,
            "provider_name": worker_ctx.provider_name,
            "requirement": worker_ctx.requirement.model_dump(),
            "is_ready": worker_ctx.is_ready,
            "distributed_backend": worker_ctx.distributed_backend,
            "bundle_count": worker_ctx.bundle_count,
            "placement_group_id": worker_ctx.placement_group_id,
            "tensor_parallel_size": worker_ctx.tensor_parallel_size,
            "vram_requirement_mode": worker_ctx.vram_requirement_mode,
            "metadata": worker_ctx.metadata,
        }

        builtin_models = {"language_model", "vision_language_model"}
        custom_model_cls = (
            None
            if self._model_metadata.model_type.value in builtin_models
            else self._model_class
        )
        custom_engine_cls = (
            None if self._engine_name == "vllm" else self._engine_class
        )

        actor_cls = _create_ray_runtime_actor_class(ray)
        actor = actor_cls.options(**actor_opts).remote(
            _src_root_path(),
            self._model_metadata.model_dump(),
            self._engine_name,
            self._engine_params,
            worker_ctx_kwargs,
            bundle_vram_gib=bundle_vrams,
            custom_model_cls=custom_model_cls,
            custom_engine_cls=custom_engine_cls,
        )
        self._actor = actor

        try:
            meta = await actor.start.remote(warmup_enabled=warmup_enabled)
            self._metadata = dict(meta) if isinstance(meta, dict) else {}
            self._is_ready = True
            logger.info(
                "RayActorServiceRuntime started: resource_id=%s actor_id=%s pg_id=%s pid=%s",
                self._execution_context.resource_id,
                self._metadata.get("actor_id"),
                self._metadata.get("placement_group_id"),
                self._metadata.get("pid"),
            )
            return self.runtime_metadata()
        except BaseException:
            self._is_ready = False
            raise

    async def infer(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if not self._is_ready or self._actor is None:
            raise EngineNotReadyError("RayActorServiceRuntime 尚未启动就绪或已停止")
        try:
            return await self._actor.infer.remote(dict(request))
        except EngineNotReadyError:
            raise
        except Exception as exc:
            if "EngineNotReadyError" in type(exc).__name__ or "Service stopped during input preprocessing" in str(exc):
                raise EngineNotReadyError(str(exc)) from exc
            raise

    async def infer_stream(
        self,
        request: Dict[str, Any],
    ) -> AsyncGenerator[Dict[str, Any], None]:
        if not self._is_ready or self._actor is None:
            raise EngineNotReadyError("RayActorServiceRuntime 尚未启动就绪或已停止")

        stream_id = f"stream-{uuid.uuid4().hex}"
        actor = self._actor
        completed = False
        open_dispatched = False
        try:
            open_dispatched = True
            await actor.open_stream.remote(stream_id, dict(request))
            while True:
                done, chunk = await actor.next_stream_chunk.remote(stream_id)
                if done:
                    completed = True
                    break
                if chunk is not None:
                    yield chunk
        except EngineNotReadyError:
            raise
        except Exception as exc:
            if (
                "EngineNotReadyError" in type(exc).__name__
                or "Service stopped during input preprocessing" in str(exc)
            ):
                raise EngineNotReadyError(str(exc)) from exc
            raise
        finally:
            # 无论是在 open_stream 期间被取消，还是迭代中途断连，均确保向远程 Actor 发送幂等 close_stream
            if open_dispatched and not completed and actor is not None:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(actor.close_stream.remote(stream_id))

    async def health_check(self) -> bool:
        if not self._is_ready or self._actor is None:
            return False
        try:
            return bool(await self._actor.health_check.remote())
        except Exception as exc:
            logger.warning("RayActorServiceRuntime health_check failed: %s", exc)
            return False

    async def stop(self) -> None:
        """卸载远程引擎并销毁 Ray Actor（未确认 Actor 退出前保留句柄并报错，遵循 D03 / D04）。"""
        self._is_ready = False
        actor = self._actor
        if actor is None:
            return

        import ray

        actor_confirmed_dead = False
        # 1. 先在 Actor 内受控执行引擎卸载；若抛出非 Actor 已退出的业务失败则保留句柄（D04）
        try:
            await actor.stop.remote()
        except ray.exceptions.RayActorError:
            actor_confirmed_dead = True

        # 2. 引擎卸载确认完成后发起 Actor 终止，捕获非取消异常继续执行真实退出核验
        if not actor_confirmed_dead:
            try:
                await actor.__ray_terminate__.remote()
            except asyncio.CancelledError:
                raise
            except ray.exceptions.RayActorError:
                actor_confirmed_dead = True
            except Exception as exc:
                logger.warning(
                    "RayActorServiceRuntime __ray_terminate__ failed: resource_id=%s err=%s",
                    self._execution_context.resource_id,
                    exc,
                )

            if not actor_confirmed_dead:
                try:
                    ray.kill(actor, no_restart=True)
                except ray.exceptions.RayActorError:
                    actor_confirmed_dead = True
                except Exception as exc:
                    logger.warning(
                        "RayActorServiceRuntime ray.kill failed: resource_id=%s err=%s",
                        self._execution_context.resource_id,
                        exc,
                    )

        # 3. 严格轮询确认 Actor 不可达；仅观察到 RayActorError 才认定退出，严禁无凭据丢弃句柄
        if not actor_confirmed_dead:
            max_polls = int(
                self._execution_context.metadata.get("actor_exit_max_polls", 50)
            )
            poll_interval = float(
                self._execution_context.metadata.get(
                    "actor_exit_poll_interval_seconds", 0.02
                )
            )
            for _ in range(max_polls):
                try:
                    await actor.get_metadata.remote()
                except asyncio.CancelledError:
                    raise
                except ray.exceptions.RayActorError:
                    actor_confirmed_dead = True
                    break
                except Exception as exc:
                    logger.warning(
                        "RayActorServiceRuntime exit probe unexpected error: resource_id=%s err=%s",
                        self._execution_context.resource_id,
                        exc,
                    )
                await asyncio.sleep(poll_interval)

        if not actor_confirmed_dead:
            raise RuntimeError(
                "Ray Actor 终止未确认（连续探活仍可响应或未观测到退出），"
                f"保留句柄以便重试：resource_id={self._execution_context.resource_id}"
            )

        self._actor = None


__all__ = [
    "RayActorServiceRuntime",
    "ServiceRuntime",
    "build_ray_coordinator_actor_options",
    "verify_visible_gpu_vram",
]
