"""单个 InferenceService 的 Ray 资源管理器。"""

import asyncio
from dataclasses import dataclass
import logging
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from core.resources.base import (
    BaseResourceManager,
    ResourceExecutionContext,
    ResourceReleaseError,
    ResourceState,
)
from core.resources.device import normalize_vram_requirement_mode
from core.resources.factory import ResourceManagerFactory
from core.types import ResourceRequirement, parse_strict_bool

if TYPE_CHECKING:
    from ray.util.placement_group import PlacementGroup

logger = logging.getLogger("core.resources.ray_manager")


# 已知加速器显存规格（仅用于静态配置预检，不代表真实集群调度保证，详见 D08）
KNOWN_GPU_VRAM_GB: Dict[str, int] = {
    "T4": 16,
    "L4": 24,
    "A10": 24,
    "A10G": 24,
    "RTX-4090": 24,
    "A100-40G": 40,
    "L40": 48,
    "L40S": 48,
    "A40": 48,
    "A6000": 48,
    "A100-80G": 80,
    "H100-80G": 80,
    "H200-141G": 141,
}

RESERVED_RAY_RESOURCE_KEYS = {
    "cpu",
    "gpu",
    "memory",
    "object_store_memory",
}


class RayResourceAllocationError(RuntimeError):
    """Ray 资源申请失败。"""


@dataclass(frozen=True)
class RayExecutionPlan:
    """单个服务副本在 Ray Placement Group 上的显式执行拓扑计划（D05 / F12）。

    说明：
    - coordinator_cpus: 协调 Actor 占用的 CPU（独立于 GPU worker，避免父 Actor 占有 GPU 导致子 worker 双重申领）。
    - tp_size: 模型张量并行度，对应计算 worker 占用的单卡 GPU bundle 数。
    - worker_bundle_indices: 每个计算 worker 绑定的 bundle 索引列表。
    """

    placement_group_name: str
    strategy: str
    tp_size: int
    gpu_bundles: int
    coordinator_cpus: float
    coordinator_gpus: float
    worker_bundle_indices: Tuple[int, ...]
    distributed_executor_backend: str


def _import_ray() -> Tuple[Any, Any, Any, Any]:
    """延迟导入 Ray 依赖，保证无 Ray 环境仍可安全导入与做静态配置校验。"""
    try:
        import ray
        from ray.util.placement_group import (
            placement_group,
            remove_placement_group,
        )
        from ray.util.scheduling_strategies import (
            PlacementGroupSchedulingStrategy,
        )
    except ImportError as exc:
        raise RayResourceAllocationError(
            "未安装 ray 运行时依赖，无法执行 Ray 资源操作"
        ) from exc

    return (
        ray,
        placement_group,
        remove_placement_group,
        PlacementGroupSchedulingStrategy,
    )


def _import_placement_group_table() -> Any:
    """延迟导入 placement_group_table 用于删除完成观测（D03 / F08）。"""
    try:
        from ray.util.placement_group import placement_group_table
    except ImportError:
        return None
    return placement_group_table


def _lookup_known_gpu_vram_gb(
    gpu_type: str,
    custom_specs: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    normalized = gpu_type.strip().upper()
    if custom_specs:
        for key, value in custom_specs.items():
            if str(key).strip().upper() == normalized:
                return float(value)
    for key, value in KNOWN_GPU_VRAM_GB.items():
        if key.upper() == normalized:
            return float(value)
    return None


async def _run_sync_with_hard_deadline(
    fn: Callable[[], bool],
    timeout_seconds: float,
) -> bool:
    """在线程中运行同步探测函数，并通过独立事件施加硬超时（防止同步线程阻塞事件循环，F09）。"""
    if timeout_seconds <= 0:
        raise asyncio.TimeoutError("removal verifier deadline exceeded")
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    if task.done():
        return bool(task.result())
    done_evt = asyncio.Event()
    task.add_done_callback(lambda _: done_evt.set())
    if not task.done():
        try:
            await asyncio.wait_for(done_evt.wait(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            task.add_done_callback(
                lambda fut: fut.exception() if not fut.cancelled() else None
            )
            raise
    return bool(task.result())


@ResourceManagerFactory.register("ray_serve")
class RayResourceManager(BaseResourceManager):
    """单个 InferenceService 独占的 Ray Placement Group 计算资源管理器。"""

    provider_name = "ray_serve"

    VALID_STRATEGIES = {
        "PACK",
        "STRICT_PACK",
        "SPREAD",
        "STRICT_SPREAD",
    }

    def __init__(
        self,
        resource_id: str,
        requirement: ResourceRequirement,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            resource_id=resource_id,
            requirement=requirement,
            options=options,
        )

        self._placement_group: Optional["PlacementGroup"] = None
        self._bundles: List[Dict[str, float]] = []
        self._removal_submitted: bool = False

        self._placement_strategy = str(
            self.options.get("placement_strategy", "PACK")
        ).upper()

        self._lifecycle_lock = asyncio.Lock()

    @property
    def native_handle(self) -> Optional["PlacementGroup"]:
        return self._placement_group

    @property
    def bundles(self) -> List[Dict[str, float]]:
        return [dict(bundle) for bundle in self._bundles]

    @property
    def placement_strategy(self) -> str:
        return self._placement_strategy

    @property
    def removal_submitted(self) -> bool:
        return self._removal_submitted

    def validate(self) -> None:
        """验证 Ray 资源配置（含保留资源键拦截、TP/显存模式一致性与已知 GPU 型号静态显存预检）。"""
        if not self.resource_id.strip():
            raise ValueError("resource_id 不能为空")

        if self._placement_strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"不支持的 Placement 策略：{self._placement_strategy}"
            )

        self._validate_positive_finite(
            self.options.get("allocation_timeout_seconds", 60.0),
            "allocation_timeout_seconds",
        )
        self._validate_positive_finite(
            self.options.get("release_timeout_seconds", 30.0),
            "release_timeout_seconds",
        )
        self._validate_positive_finite(
            self.options.get("release_poll_interval_seconds", 0.2),
            "release_poll_interval_seconds",
        )

        vram_mode = normalize_vram_requirement_mode(
            str(self.options.get("vram_requirement_mode", "per_gpu"))
        )

        # F12：构造期即校验执行计划与 TP 并行度合法性
        self.build_execution_plan()

        custom_resources = self.options.get("custom_resources", {})
        if not isinstance(custom_resources, dict):
            raise ValueError("custom_resources 必须是字典")

        seen_normalized_keys = set()
        for raw_name, amount in custom_resources.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("自定义资源名称必须是非空字符串")

            cleaned_name = raw_name.strip()
            lowered_name = cleaned_name.lower()
            if lowered_name in RESERVED_RAY_RESOURCE_KEYS:
                raise ValueError(
                    f"custom_resources 禁止覆盖标准保留资源键：{cleaned_name}"
                )
            if lowered_name in seen_normalized_keys:
                raise ValueError(
                    f"custom_resources 包含重复资源键：{cleaned_name}"
                )
            seen_normalized_keys.add(lowered_name)

            if isinstance(amount, bool):
                raise ValueError(
                    f"自定义资源数量不能为布尔值：{cleaned_name}={amount}"
                )
            self._validate_positive_finite(amount, f"custom_resources[{cleaned_name}]")

        # D08：静态显存规格预检（仅作配置期预检，不能替代真实 Worker 设备校验）
        if self.requirement.gpu_count > 0 and self.requirement.gpu_type:
            custom_specs = self.options.get("gpu_vram_specs")
            if custom_specs is not None and not isinstance(custom_specs, dict):
                raise ValueError("gpu_vram_specs 必须是字典")

            per_gpu_vram = _lookup_known_gpu_vram_gb(
                self.requirement.gpu_type,
                custom_specs=custom_specs,
            )
            if per_gpu_vram is None:
                if not parse_strict_bool(
                    self.options.get("allow_unknown_gpu_type", True),
                    "allow_unknown_gpu_type",
                ):
                    raise ValueError(
                        f"未知 GPU 型号规格，无法完成显存预检：{self.requirement.gpu_type}"
                    )
            else:
                available_vram = (
                    per_gpu_vram * self.requirement.gpu_count
                    if vram_mode == "total"
                    else per_gpu_vram
                )
                if available_vram < self.requirement.min_vram_gb:
                    raise ValueError(
                        f"GPU 型号 [{self.requirement.gpu_type}] 可用显存 "
                        f"({available_vram}GB, mode={vram_mode}) "
                        f"低于所需 min_vram_gb ({self.requirement.min_vram_gb}GB)"
                    )

    async def allocate(self) -> None:
        """为当前 InferenceService 申请 Ray Placement Group 资源。"""
        async with self._lifecycle_lock:
            if self.state == ResourceState.ALLOCATED:
                return

            if self.state == ResourceState.ALLOCATING:
                raise RayResourceAllocationError(
                    f"Ray 资源正在申请中：{self.resource_id}"
                )

            if self._placement_group is not None:
                raise RayResourceAllocationError(
                    "旧 Placement Group 句柄尚未确认释放，禁止重复分配："
                    f"resource_id={self.resource_id}, state={self.state.value}"
                )

            (
                ray,
                placement_group,
                remove_placement_group,
                _,
            ) = _import_ray()

            if not ray.is_initialized():
                raise RayResourceAllocationError(
                    "Ray 尚未初始化；Ray 集群连接应由应用生命周期统一初始化"
                )

            self.state = ResourceState.ALLOCATING
            self._last_error = None
            self._removal_submitted = False
            placement: Optional["PlacementGroup"] = None
            bundles: List[Dict[str, float]] = []

            try:
                bundles = self._build_bundles()

                pg_kwargs: Dict[str, Any] = {
                    "bundles": bundles,
                    "strategy": self._placement_strategy,
                    "name": self._placement_group_name(),
                }
                if self.options.get("lifetime") is not None:
                    pg_kwargs["lifetime"] = self.options.get("lifetime")
                label_selectors = self._build_label_selectors(bundles)
                if label_selectors is not None:
                    pg_kwargs["bundle_label_selector"] = label_selectors

                placement = placement_group(**pg_kwargs)

                timeout = float(
                    self.options.get("allocation_timeout_seconds", 60.0)
                )

                await asyncio.wait_for(
                    placement.ready(),
                    timeout=timeout,
                )

                self._bundles = bundles
                self._placement_group = placement
                self.state = ResourceState.ALLOCATED
                logger.info(
                    "Ray Placement Group allocated: resource_id=%s pg_name=%s bundles=%d",
                    self.resource_id,
                    self._placement_group_name(),
                    len(bundles),
                )

            except asyncio.TimeoutError as exc:
                self._state_and_rollback_after_alloc_failure(
                    placement, bundles, f"TimeoutError: {exc}"
                )
                await self._rollback_failed_allocation(
                    placement, remove_placement_group
                )
                raise RayResourceAllocationError(
                    f"Ray 资源申请超时：resource_id={self.resource_id}"
                ) from exc

            except BaseException as exc:
                self._state_and_rollback_after_alloc_failure(
                    placement, bundles, f"{type(exc).__name__}: {exc}"
                )
                await self._rollback_failed_allocation(
                    placement, remove_placement_group
                )
                raise

    def _state_and_rollback_after_alloc_failure(
        self,
        placement: Optional["PlacementGroup"],
        bundles: List[Dict[str, float]],
        error_msg: str,
    ) -> None:
        self.state = ResourceState.FAILED
        self._last_error = error_msg
        if placement is not None:
            self._placement_group = placement
            self._bundles = bundles

    async def _rollback_failed_allocation(
        self,
        placement: Optional["PlacementGroup"],
        remove_placement_group: Any,
    ) -> None:
        """分配失败或超时时尝试清理局部 Placement Group；若清理失败则保留句柄供后续重试（T01）。"""
        if placement is None:
            self._placement_group = None
            self._bundles = []
            return

        try:
            await asyncio.to_thread(remove_placement_group, placement)
            self._removal_submitted = True
            confirmed = await self._confirm_removal(placement)
            if confirmed:
                self._placement_group = None
                self._bundles = []
                self._removal_submitted = False
            else:
                self._last_error = (
                    f"{self._last_error}; rollback removal confirmation pending"
                )
                logger.error(
                    "Ray allocate rollback removal not confirmed; handle retained: resource_id=%s",
                    self.resource_id,
                )
        except BaseException as cleanup_exc:
            self._last_error = (
                f"{self._last_error}; rollback cleanup failed: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )
            logger.error(
                "Ray allocate rollback cleanup failed; handle retained: resource_id=%s err=%s",
                self.resource_id,
                cleanup_exc,
            )

    def build_execution_plan(self, tp_size: Optional[int] = None) -> RayExecutionPlan:
        """构建协调 Actor 与计算 Worker 的单一权威拓扑计划（D05 / F12）。"""
        gpu_count = self.requirement.gpu_count
        configured_tp = (
            tp_size
            if tp_size is not None
            else self.options.get("tensor_parallel_size")
        )
        resolved_tp = gpu_count if configured_tp is None else configured_tp

        if gpu_count > 0:
            if (
                not isinstance(resolved_tp, int)
                or isinstance(resolved_tp, bool)
                or resolved_tp < 1
                or resolved_tp > gpu_count
            ):
                raise ValueError(
                    f"Ray 执行计划的 tp_size({resolved_tp}) 必须在 [1, {gpu_count}] 范围内"
                )
            if (
                configured_tp is not None
                and resolved_tp != gpu_count
                and not parse_strict_bool(
                    self.options.get("allow_unused_gpus", False),
                    "allow_unused_gpus",
                )
            ):
                raise ValueError(
                    f"Ray Placement Group gpu_count({gpu_count}) 与 tensor_parallel_size({resolved_tp}) "
                    "不一致，禁止无意预留闲置 GPU Bundle"
                )
        elif configured_tp is not None:
            if (
                not isinstance(resolved_tp, int)
                or isinstance(resolved_tp, bool)
                or resolved_tp != 0
            ):
                raise ValueError(
                    f"纯 CPU 资源配置 (gpu_count=0) 不能指定正数 tensor_parallel_size({resolved_tp})"
                )

        # Engines that predict inside the actor can claim its single GPU.
        coordinator_owns_gpu = parse_strict_bool(
            self.options.get("coordinator_owns_gpu", False), "coordinator_owns_gpu"
        )
        if coordinator_owns_gpu and gpu_count != 1:
            raise ValueError("A GPU-owning coordinator requires exactly one GPU")
        coordinator_cpus = float(self.options.get("coordinator_cpus", 0.0))
        if isinstance(self.options.get("coordinator_cpus", 0.0), bool) or not math.isfinite(
            coordinator_cpus
        ) or coordinator_cpus < 0:
            raise ValueError("coordinator_cpus 必须是大于等于 0 的有限数值")

        bundle_indices = tuple(range(resolved_tp)) if gpu_count > 0 else (0,)
        backend = (
            "ray"
            if (
                gpu_count > 1
                or parse_strict_bool(
                    self.options.get("use_ray_executor", False),
                    "use_ray_executor",
                )
            )
            else "mp"
        )
        return RayExecutionPlan(
            placement_group_name=self._placement_group_name(),
            strategy=self._placement_strategy,
            tp_size=resolved_tp,
            gpu_bundles=gpu_count,
            coordinator_cpus=coordinator_cpus,
            coordinator_gpus=float(coordinator_owns_gpu),
            worker_bundle_indices=bundle_indices,
            distributed_executor_backend=backend,
        )

    def execution_options(self, slot: int = -1) -> Dict[str, Any]:
        """返回 Engine/Runtime 创建 Ray Worker 时需要的调度策略参数。"""
        if not self.is_ready:
            raise RuntimeError(
                "Ray 资源尚未分配："
                f"resource_id={self.resource_id}, state={self.state.value}"
            )

        if self._placement_group is None:
            raise RuntimeError("Placement Group 不存在")

        if slot < -1 or slot >= len(self._bundles):
            raise ValueError(
                f"Bundle 索引越界：slot={slot}, bundle_count={len(self._bundles)}"
            )

        (
            _,
            _,
            _,
            PlacementGroupSchedulingStrategy,
        ) = _import_ray()

        return {
            "scheduling_strategy": PlacementGroupSchedulingStrategy(
                placement_group=self._placement_group,
                placement_group_bundle_index=slot,
                placement_group_capture_child_tasks=True,
            )
        }

    def execution_context(self) -> ResourceExecutionContext:
        """暴露窄执行上下文给引擎与运行时，隐藏资源生命周期控制权（F07 / F12）。"""
        plan = self.build_execution_plan()
        pg_id = None
        sched_opts: Dict[str, Any] = {}
        coordinator_slot = 0 if self._bundles else -1
        if self.is_ready and self._placement_group is not None:
            raw_pg_id = getattr(self._placement_group, "id", None)
            if raw_pg_id is not None and hasattr(raw_pg_id, "hex"):
                pg_id = str(raw_pg_id.hex())
            elif raw_pg_id is not None:
                pg_id = str(raw_pg_id)
            else:
                pg_id = self._placement_group_name()
            try:
                sched_opts = self.execution_options(slot=coordinator_slot)
                sched_opts["placement_group"] = self._placement_group
                sched_opts["bundle_index"] = coordinator_slot
            except Exception:
                sched_opts = {}

        return ResourceExecutionContext(
            resource_id=self.resource_id,
            provider_name=self.provider_name,
            requirement=self.requirement.model_copy(deep=True),
            is_ready=self.is_ready,
            distributed_backend=plan.distributed_executor_backend,
            bundle_count=(
                len(self._bundles)
                if self._bundles
                else max(1, self.requirement.gpu_count)
            ),
            placement_group_id=pg_id,
            tensor_parallel_size=(
                plan.tp_size if self.requirement.gpu_count > 0 else None
            ),
            vram_requirement_mode=self._resolved_vram_mode(),
            scheduling_options=sched_opts,
            metadata={
                "placement_group_name": plan.placement_group_name,
                "strategy": plan.strategy,
                "execution_plan": plan,
                "coordinator_bundle_index": coordinator_slot,
                "vram_mode_explicit": "vram_requirement_mode" in self.options,
                "tp_size_explicit": "tensor_parallel_size" in self.options,
            },
        )

    async def health_check(self) -> bool:
        """检查当前 Placement Group 是否仍然可用（优先查表校验 state=='CREATED'，避免 wait(0) 零超时误判）。"""
        if (
            self.state != ResourceState.ALLOCATED
            or self._placement_group is None
        ):
            return False

        health_timeout = float(
            self.options.get("health_check_timeout_seconds", 5.0)
        )
        try:
            ray, _, _, _ = _import_ray()
            if not ray.is_initialized():
                logger.warning(
                    "RayResourceManager health_check failed (Ray not initialized): resource_id=%s",
                    self.resource_id,
                )
                return False

            pg_table = _import_placement_group_table()
            if pg_table is not None:
                info = await asyncio.wait_for(
                    asyncio.to_thread(pg_table, self._placement_group),
                    timeout=health_timeout,
                )
                if isinstance(info, dict) and isinstance(info.get("state"), str):
                    state = info["state"].strip().upper()
                    if state == "CREATED":
                        return True
                    logger.warning(
                        "Ray Placement Group unhealthy: resource_id=%s state=%s",
                        self.resource_id,
                        state,
                    )
                    return False

            wait_seconds = max(1, int(math.ceil(health_timeout)))
            healthy = bool(
                await asyncio.to_thread(
                    self._placement_group.wait,
                    wait_seconds,
                )
            )
            if not healthy:
                logger.warning(
                    "Ray Placement Group wait(%ds) returned False: resource_id=%s",
                    wait_seconds,
                    self.resource_id,
                )
            return healthy
        except Exception as exc:
            logger.warning(
                "RayResourceManager health_check failed: resource_id=%s err=%s",
                self.resource_id,
                exc,
            )
            return False

    async def release(self) -> None:
        """释放并确认回收当前 InferenceService 的 Ray 资源（T01 & D03 & F08）。

        - 删除提交失败或删除确认超时时保留 `_placement_group` 与 `_bundles`，置为 `FAILED`，
          后续再次调用 `release()` 将对同一句柄继续重试。
        - 仅在观察到删除确认后才清空句柄并置为 `RELEASED`。
        """
        async with self._lifecycle_lock:
            if (
                self.state in {ResourceState.CREATED, ResourceState.RELEASED}
                and self._placement_group is None
            ):
                self.state = ResourceState.RELEASED
                self._last_error = None
                return

            placement = self._placement_group
            if placement is None:
                self._bundles = []
                self._removal_submitted = False
                self.state = ResourceState.RELEASED
                self._last_error = None
                return

            self.state = ResourceState.RELEASING

            try:
                (
                    _,
                    _,
                    remove_placement_group,
                    _,
                ) = _import_ray()

                await asyncio.to_thread(
                    remove_placement_group,
                    placement,
                )
                self._removal_submitted = True

                confirmed = await self._confirm_removal(placement)
                if not confirmed:
                    self.state = ResourceState.FAILED
                    detail = self._last_error or "在超时窗口内未观测到 state=='REMOVED'"
                    self._last_error = (
                        "Ray Placement Group 删除请求已提交，但未确认完全移除："
                        f"resource_id={self.resource_id} ({detail})"
                    )
                    logger.error(self._last_error)
                    raise ResourceReleaseError(self._last_error)

                # 仅在确认移除完成后才清空句柄与状态
                self._placement_group = None
                self._bundles = []
                self._removal_submitted = False
                self._last_error = None
                self.state = ResourceState.RELEASED
                logger.info(
                    "Ray Placement Group released and confirmed: resource_id=%s",
                    self.resource_id,
                )

            except BaseException as exc:
                self.state = ResourceState.FAILED
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Ray Placement Group release failed; handle retained for retry: "
                    "resource_id=%s err=%s",
                    self.resource_id,
                    exc,
                )
                raise

    async def _confirm_removal(self, placement: Any) -> bool:
        """轮询确认 Placement Group 已从集群移除（D03 / F08 / F09）。

        严格要求：
        - 若未注入自定义 `removal_verifier`，必须能够导入 `placement_group_table`；
          缺少观测接口时返回 False 并保留句柄，严禁假定删除成功（F08）。
        - 返回字典必须显式包含 `state` 且规范化后等于 `"REMOVED"` 才视为确认完成（F08）。
        - 单次同步查询受剩余截止时间硬保护（F09）。
        """
        verifier = self.options.get("removal_verifier")
        if verifier is None:
            pg_table = _import_placement_group_table()
            if pg_table is None:
                self._last_error = (
                    "缺少 ray.util.placement_group.placement_group_table 观测接口，"
                    "拒绝无凭据确认 Placement Group 删除完成"
                )
                return False

            def _default_verifier(pg: Any) -> bool:
                info = pg_table(pg)
                if not isinstance(info, dict) or "state" not in info:
                    return False
                raw_state = info.get("state")
                if not isinstance(raw_state, str):
                    return False
                return raw_state.strip().upper() == "REMOVED"

            verifier = _default_verifier

        timeout = float(self.options.get("release_timeout_seconds", 30.0))
        poll_interval = float(
            self.options.get("release_poll_interval_seconds", 0.2)
        )
        deadline = time.monotonic() + timeout

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False

            try:
                is_removed = await _run_sync_with_hard_deadline(
                    lambda: bool(verifier(placement)),
                    timeout_seconds=remaining,
                )
            except asyncio.TimeoutError:
                self._last_error = (
                    f"Placement Group 删除确认查询超时 ({timeout}s)"
                )
                return False
            except Exception as exc:
                self._last_error = (
                    f"Placement Group 删除确认查询失败: {type(exc).__name__}: {exc}"
                )
                return False

            if is_removed:
                return True

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(poll_interval, remaining))

    def _build_bundles(self) -> List[Dict[str, float]]:
        """把 ResourceRequirement 转换为 Ray Bundles。

        custom_resources 表示每个 bundle 附加的自定义资源需求（禁止覆盖 CPU/GPU/memory）。
        """
        requirement = self.requirement

        custom_resources: Dict[str, float] = {}
        for raw_name, amount in self.options.get("custom_resources", {}).items():
            cleaned = str(raw_name).strip()
            if cleaned.lower() in RESERVED_RAY_RESOURCE_KEYS:
                raise ValueError(
                    f"custom_resources 禁止覆盖标准保留资源键：{cleaned}"
                )
            custom_resources[cleaned] = float(amount)

        if requirement.gpu_count <= 0:
            bundle: Dict[str, float] = {
                "CPU": requirement.cpu_cores,
                "memory": float(requirement.memory_gb * 1024**3),
            }
            bundle.update(custom_resources)
            return [bundle]

        cpu_per_gpu = requirement.cpu_cores / requirement.gpu_count
        memory_per_gpu = (
            requirement.memory_gb * 1024**3 / requirement.gpu_count
        )

        bundles: List[Dict[str, float]] = []
        for _ in range(requirement.gpu_count):
            bundle = {
                "CPU": cpu_per_gpu,
                "GPU": 1.0,
                "memory": float(memory_per_gpu),
            }
            bundle.update(custom_resources)
            bundles.append(bundle)

        return bundles

    def _build_label_selectors(
        self,
        bundles: List[Dict[str, float]],
    ) -> Optional[List[Dict[str, str]]]:
        """按 GPU 类型约束每个 Bundle（支持显式 label 映射，D08）。"""
        gpu_type = self.requirement.gpu_type
        if not gpu_type:
            return None

        label_map = self.options.get("accelerator_label_map", {})
        resolved_label = (
            str(label_map[gpu_type]).strip()
            if isinstance(label_map, dict) and gpu_type in label_map
            else gpu_type
        )

        return [
            {"ray.io/accelerator-type": resolved_label}
            for _ in bundles
        ]

    def _placement_group_name(self) -> str:
        return f"dsp-resource-{self.resource_id}"

    @staticmethod
    def _validate_positive_finite(value: Any, field_name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{field_name} 不能为布尔值")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} 必须是有效数值") from exc
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(f"{field_name} 必须是大于 0 的有限数值")
        return numeric
