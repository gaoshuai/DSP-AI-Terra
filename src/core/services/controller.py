"""多个 InferenceService 的进程内生命周期管理器（T02 / T03 / F02 / F03）。"""

import asyncio
import logging
from typing import Dict, List, Optional

from core.services.config import InferenceServiceConfig
from core.services.errors import (
    InferenceServiceTerminatedError,
    ServiceAlreadyExistsError,
    ServiceCleanupPendingError,
    ServiceControllerClosedError,
    ServiceControllerShutdownError,
    ServiceNotFoundError,
)
from core.services.inference_service import (
    InferenceService,
    InferenceServiceState,
)

logger = logging.getLogger("core.services.controller")


def _is_service_fully_cleaned(service: InferenceService) -> bool:
    """判断服务是否已完成永久终止且不存在任何待回收的底层句柄。"""
    return (
        service.state == InferenceServiceState.TERMINATED
        and not service._needs_prior_cleanup()
    )


class ServiceController:
    """同一进程内多个 InferenceService 的管理器。

    关键保证（T02 / T03 / F02 / F03）：
    - 目录修改受全局 `_lock` 保护，但耗时的模型加载/排空/清理不占用全局锁。
    - 统一由 `_deletion_tasks` 持有所有正在执行的永久清理任务引用；调用方取消等待不会导致
      清理任务丢失或服务永久滞留在 `_deleting_services` 中（F03）。
    - `shutdown()` 汇合全部活跃服务、失败待重试服务以及所有已在途的 `_deletion_tasks`，
      确保进行中的删除清理全部收敛后才返回并置 `is_closed=True`（F02）。
    """

    def __init__(self) -> None:
        self._services: Dict[str, InferenceService] = {}
        self._deleting_services: Dict[str, InferenceService] = {}
        self._deletion_tasks: Dict[str, asyncio.Task[None]] = {}
        self._failed_cleanups: Dict[str, InferenceService] = {}

        self._lock = asyncio.Lock()
        self._closing: bool = False
        self._closed: bool = False
        self._shutdown_task: Optional[asyncio.Task[None]] = None

    @property
    def service_count(self) -> int:
        return len(self._services)

    @property
    def deleting_count(self) -> int:
        return len(self._deleting_services)

    @property
    def failed_cleanup_count(self) -> int:
        return len(self._failed_cleanups)

    @property
    def is_closing(self) -> bool:
        return self._closing

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _spawn_cleanup_task_locked(
        self,
        service_id: str,
        service: InferenceService,
    ) -> asyncio.Task[None]:
        """在持有 `_lock` 前提下启动或复用持久清理任务。"""
        existing = self._deletion_tasks.get(service_id)
        if existing is not None and not existing.done():
            return existing

        service.mark_terminated()
        self._deleting_services[service_id] = service
        task = asyncio.create_task(
            self._execute_service_cleanup(service_id, service)
        )
        # 避免无人等待时产生未检索任务异常警告（失败已记录到 _failed_cleanups）
        task.add_done_callback(
            lambda fut: fut.exception() if not fut.cancelled() else None
        )
        self._deletion_tasks[service_id] = task
        return task

    async def _execute_service_cleanup(
        self,
        service_id: str,
        service: InferenceService,
    ) -> None:
        """Controller 拥有的持久清理任务：在 finally 中原子收敛目录状态（F02 / F03）。"""
        cleanup_exc: Optional[BaseException] = None
        try:
            await service.stop(permanent=True)
        except BaseException as exc:
            cleanup_exc = exc
            if not _is_service_fully_cleaned(service):
                logger.error(
                    "Service cleanup failed; retained in failed_cleanups: "
                    "service_id=%s err=%s",
                    service_id,
                    exc,
                )
        finally:
            current_task = asyncio.current_task()
            async with self._lock:
                is_owner = self._deletion_tasks.get(service_id) is current_task
                if is_owner:
                    self._deleting_services.pop(service_id, None)
                    self._deletion_tasks.pop(service_id, None)

                if _is_service_fully_cleaned(service):
                    if is_owner or service_id not in self._deletion_tasks:
                        self._failed_cleanups.pop(service_id, None)
                elif is_owner:
                    self._failed_cleanups[service_id] = service

                if (
                    self._closing
                    and not self._services
                    and not self._deleting_services
                    and not self._deletion_tasks
                    and not self._failed_cleanups
                ):
                    self._closed = True

        if cleanup_exc is not None:
            raise cleanup_exc

    async def create_service(
        self,
        config: InferenceServiceConfig,
        start: bool = False,
    ) -> InferenceService:
        """创建并登记一个 InferenceService（同 ID 同配置幂等，异配置冲突，清理未完阻止复用）。"""
        self._ensure_open()

        async with self._lock:
            self._ensure_open()

            if (
                config.service_id in self._deleting_services
                or config.service_id in self._failed_cleanups
            ):
                raise ServiceCleanupPendingError(
                    f"相同 service_id 的旧服务清理尚未完成，禁止重建：{config.service_id}",
                    service_id=config.service_id,
                    error_code="SERVICE_CLEANUP_PENDING",
                )

            existing = self._services.get(config.service_id)
            if existing is not None:
                if existing.config == config:
                    service = existing
                else:
                    raise ServiceAlreadyExistsError(
                        f"相同 service_id 已存在不同配置的服务：{config.service_id}",
                        service_id=config.service_id,
                        error_code="SERVICE_ALREADY_EXISTS",
                    )
            else:
                service = InferenceService(config)
                self._services[config.service_id] = service

        if start:
            await self._start_and_verify_ownership(config.service_id, service)

        return service

    def get_service(self, service_id: str) -> InferenceService:
        """查询指定活跃服务。"""
        service = self._services.get(service_id)
        if service is None:
            raise ServiceNotFoundError(
                f"InferenceService 不存在：{service_id}",
                service_id=service_id,
                error_code="SERVICE_NOT_FOUND",
            )
        return service

    def list_services(self) -> List[InferenceService]:
        """返回当前全部活跃目录中的服务。"""
        return list(self._services.values())

    def list_services_by_state(
        self,
        state: InferenceServiceState,
    ) -> List[InferenceService]:
        """按运行状态查询服务。"""
        return [
            service
            for service in self._services.values()
            if service.state == state
        ]

    def list_failed_cleanups(self) -> List[InferenceService]:
        """返回当前清理失败、待重试回收的服务列表（T03）。"""
        return list(self._failed_cleanups.values())

    def get_failed_cleanup(self, service_id: str) -> InferenceService:
        """按 service_id 查询待重试清理的失败服务。"""
        service = self._failed_cleanups.get(service_id)
        if service is None:
            raise ServiceNotFoundError(
                f"未找到待重试清理的服务：{service_id}",
                service_id=service_id,
                error_code="FAILED_CLEANUP_NOT_FOUND",
            )
        return service

    async def start_service(self, service_id: str) -> None:
        """启动指定服务。"""
        self._ensure_open()
        service = self.get_service(service_id)
        await self._start_and_verify_ownership(service_id, service)

    async def stop_service(self, service_id: str) -> None:
        """停止指定服务（不删除，后续可再次启动）。"""
        service = self.get_service(service_id)
        await service.stop(permanent=False)

    async def restart_service(self, service_id: str) -> None:
        """原子重启指定服务，并防范与 delete/shutdown 并发竞争（T02 / F02）。"""
        self._ensure_open()
        service = self.get_service(service_id)

        try:
            await service.restart()
        except InferenceServiceTerminatedError as exc:
            async with self._lock:
                if self._closing or self._closed:
                    raise ServiceControllerClosedError(
                        "ServiceController 正在关闭或已关闭",
                        service_id=service_id,
                        error_code="CONTROLLER_CLOSED",
                    ) from exc
            raise ServiceNotFoundError(
                f"InferenceService 在重启期间已被移除：{service_id}",
                service_id=service_id,
                error_code="SERVICE_NOT_FOUND",
            ) from exc

        await self._verify_ownership_or_cleanup(service_id, service)

    async def health_check_service(self, service_id: str) -> bool:
        """检查指定服务健康状态。"""
        service = self.get_service(service_id)
        return await service.health_check()

    async def delete_service(self, service_id: str) -> None:
        """永久终止、停止并清理指定服务；清理失败时转入 failed_cleanups 供重试（T03 / F02）。"""
        async with self._lock:
            service = self._services.pop(service_id, None)
            if service is None:
                service = self._failed_cleanups.pop(service_id, None)
            if service is None:
                if service_id in self._deleting_services:
                    raise ServiceCleanupPendingError(
                        f"InferenceService 正在删除清理中：{service_id}",
                        service_id=service_id,
                        error_code="SERVICE_DELETING",
                    )
                raise ServiceNotFoundError(
                    f"InferenceService 不存在：{service_id}",
                    service_id=service_id,
                    error_code="SERVICE_NOT_FOUND",
                )

            cleanup_task = self._spawn_cleanup_task_locked(service_id, service)

        await asyncio.shield(cleanup_task)

    async def retry_cleanup(
        self,
        service_id: Optional[str] = None,
    ) -> Dict[str, BaseException]:
        """重试清理单个或全部清理失败的服务（T03 / F03）。

        - 若外部调用者在等待期间被取消（CancelledError），在 finally 中将未完成清理的对象
          安全回写至 `_failed_cleanups`（或取消并收敛在途重试协程），杜绝永久滞留在 `deleting` 目录（F03）。
        """
        tasks_to_wait: Dict[str, asyncio.Task[None]] = {}
        targets: Dict[str, InferenceService] = {}

        async with self._lock:
            if service_id is not None:
                target = self._failed_cleanups.pop(service_id, None)
                if target is not None:
                    targets[service_id] = target
                    tasks_to_wait[service_id] = self._spawn_cleanup_task_locked(
                        service_id, target
                    )
                elif service_id in self._deletion_tasks:
                    targets[service_id] = self._deleting_services[service_id]
                    tasks_to_wait[service_id] = self._deletion_tasks[service_id]
                else:
                    raise ServiceNotFoundError(
                        f"未找到待重试清理的服务：{service_id}",
                        service_id=service_id,
                        error_code="FAILED_CLEANUP_NOT_FOUND",
                    )
            else:
                pending_failed = dict(self._failed_cleanups)
                self._failed_cleanups.clear()
                for sid, svc in pending_failed.items():
                    targets[sid] = svc
                    tasks_to_wait[sid] = self._spawn_cleanup_task_locked(sid, svc)
                for sid, existing_task in self._deletion_tasks.items():
                    if sid not in tasks_to_wait and sid in self._deleting_services:
                        targets[sid] = self._deleting_services[sid]
                        tasks_to_wait[sid] = existing_task

        if not tasks_to_wait:
            async with self._lock:
                if (
                    self._closing
                    and not self._services
                    and not self._deleting_services
                    and not self._deletion_tasks
                    and not self._failed_cleanups
                ):
                    self._closed = True
            return {}

        remaining_errors: Dict[str, BaseException] = {}
        completed_normally = False
        try:
            results = await asyncio.gather(
                *(asyncio.shield(t) for t in tasks_to_wait.values()),
                return_exceptions=True,
            )
            completed_normally = True
        finally:
            if not completed_normally:
                # F03：外部等待被取消时，确保尚未终结的重试项不会遗留在 deleting 而查不到 failed 记录
                async with self._lock:
                    for sid, svc in targets.items():
                        task = tasks_to_wait[sid]
                        if not task.done():
                            # 保留后台清理任务在 _deletion_tasks 供 shutdown 汇合，
                            # 同时若调用方希望立即可见失败重试账目，发起取消收敛并登记回 failed_cleanups
                            task.cancel()
                        if not _is_service_fully_cleaned(svc):
                            self._deleting_services.pop(sid, None)
                            self._deletion_tasks.pop(sid, None)
                            self._failed_cleanups[sid] = svc

        for sid, svc, res in zip(tasks_to_wait.keys(), targets.values(), results):
            if isinstance(res, BaseException) and not _is_service_fully_cleaned(svc):
                remaining_errors[sid] = res

        return remaining_errors

    async def shutdown(self) -> None:
        """关闭 Controller 并汇合回收全部活跃、失败及正在删除中的服务（T03 / F02）。"""
        async with self._lock:
            if (
                self._closed
                and not self._services
                and not self._deleting_services
                and not self._deletion_tasks
                and not self._failed_cleanups
            ):
                return

            if self._shutdown_task is not None and not self._shutdown_task.done():
                existing_task = self._shutdown_task
            else:
                self._closing = True
                existing_task = asyncio.create_task(self._run_shutdown_round())
                self._shutdown_task = existing_task

        await asyncio.shield(existing_task)

    async def _run_shutdown_round(self) -> None:
        errors: Dict[str, BaseException] = {}
        try:
            while True:
                async with self._lock:
                    new_batch: Dict[str, InferenceService] = {}
                    new_batch.update(self._services)
                    self._services.clear()
                    new_batch.update(self._failed_cleanups)
                    self._failed_cleanups.clear()

                    for sid, svc in new_batch.items():
                        self._spawn_cleanup_task_locked(sid, svc)

                    # F02：完整纳入所有已在途的删除清理任务（_deletion_tasks）
                    active_tasks = dict(self._deletion_tasks)
                    active_targets = {
                        sid: self._deleting_services[sid]
                        for sid in active_tasks
                        if sid in self._deleting_services
                    }

                if not active_tasks:
                    break

                results = await asyncio.gather(
                    *(asyncio.shield(t) for t in active_tasks.values()),
                    return_exceptions=True,
                )

                for sid, res in zip(active_tasks.keys(), results):
                    svc = active_targets.get(sid)
                    if isinstance(res, BaseException) and (
                        svc is None or not _is_service_fully_cleaned(svc)
                    ):
                        errors[sid] = res
                    elif svc is not None and not _is_service_fully_cleaned(svc):
                        errors[sid] = RuntimeError(
                            f"Service cleanup did not reach TERMINATED: {sid}"
                        )

                async with self._lock:
                    if not self._services and not self._deletion_tasks:
                        break

            async with self._lock:
                if (
                    not self._services
                    and not self._deleting_services
                    and not self._deletion_tasks
                    and not self._failed_cleanups
                ):
                    self._closed = True
        finally:
            async with self._lock:
                self._shutdown_task = None

        if errors:
            failed_ids = ", ".join(sorted(errors.keys()))
            logger.error(
                "ServiceController shutdown completed with cleanup failures: [%s]",
                failed_ids,
            )
            raise ServiceControllerShutdownError(
                f"ServiceController 关闭时存在清理失败的服务：[{failed_ids}]",
                errors=errors,
            )

    async def _start_and_verify_ownership(
        self,
        service_id: str,
        service: InferenceService,
    ) -> None:
        async with self._lock:
            if (
                self._closing
                or self._closed
                or self._services.get(service_id) is not service
            ):
                self._ensure_open()
                raise ServiceNotFoundError(
                    f"InferenceService 在启动前已被移除：{service_id}",
                    service_id=service_id,
                    error_code="SERVICE_NOT_FOUND",
                )

        try:
            await service.start()
        except InferenceServiceTerminatedError as exc:
            async with self._lock:
                if self._closing or self._closed:
                    raise ServiceControllerClosedError(
                        "ServiceController 正在关闭或已关闭",
                        service_id=service_id,
                        error_code="CONTROLLER_CLOSED",
                    ) from exc
            raise ServiceNotFoundError(
                f"InferenceService 在启动期间已被移除：{service_id}",
                service_id=service_id,
                error_code="SERVICE_NOT_FOUND",
            ) from exc

        await self._verify_ownership_or_cleanup(service_id, service)

    async def _verify_ownership_or_cleanup(
        self,
        service_id: str,
        service: InferenceService,
    ) -> None:
        cleanup_task: Optional[asyncio.Task[None]] = None
        is_closing_or_closed = False
        async with self._lock:
            is_closing_or_closed = self._closing or self._closed
            if (
                is_closing_or_closed
                or self._services.get(service_id) is not service
            ):
                cleanup_task = self._spawn_cleanup_task_locked(service_id, service)

        if cleanup_task is not None:
            await asyncio.shield(cleanup_task)

            if is_closing_or_closed:
                raise ServiceControllerClosedError(
                    "ServiceController 正在关闭或已关闭",
                    service_id=service_id,
                    error_code="CONTROLLER_CLOSED",
                )
            raise ServiceNotFoundError(
                f"InferenceService 在操作期间已被移除：{service_id}",
                service_id=service_id,
                error_code="SERVICE_NOT_FOUND",
            )

    def _ensure_open(self) -> None:
        if self._closing or self._closed:
            raise ServiceControllerClosedError(
                "ServiceController 正在关闭或已关闭",
                error_code="CONTROLLER_CLOSED",
            )
