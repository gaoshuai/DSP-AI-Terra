"""InferenceService 和 ServiceController 结构化异常定义（兼容 Python >= 3.10）。"""

from typing import Dict, Optional


class InferenceServiceError(RuntimeError):
    """InferenceService 基础异常。"""

    def __init__(
        self,
        message: str,
        *,
        service_id: Optional[str] = None,
        error_code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.service_id = service_id
        self.error_code = error_code


class InferenceServiceNotReadyError(InferenceServiceError):
    """InferenceService 尚未准备好。"""


class InferenceServiceStartError(InferenceServiceError):
    """InferenceService 启动失败。"""


class InferenceServiceStopError(InferenceServiceError):
    """InferenceService 停止或清理失败。"""


class InferenceServiceTerminatedError(InferenceServiceError):
    """InferenceService 已被永久终止（删除/关闭），禁止重新启动。"""


class ServiceControllerError(RuntimeError):
    """ServiceController 基础异常。"""

    def __init__(
        self,
        message: str,
        *,
        service_id: Optional[str] = None,
        error_code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.service_id = service_id
        self.error_code = error_code


class ServiceAlreadyExistsError(ServiceControllerError):
    """相同 ID 的服务已经存在。"""


class ServiceCleanupPendingError(ServiceControllerError):
    """相同 ID 的旧服务清理尚未完成，禁止复用该服务 ID 与资源名。"""


class ServiceNotFoundError(ServiceControllerError):
    """指定服务不存在。"""


class ServiceControllerClosedError(ServiceControllerError):
    """ServiceController 已经关闭。"""


class ServiceControllerShutdownError(ServiceControllerError):
    """ServiceController 关闭过程中存在未完成清理的服务（兼容 Python 3.10，不依赖 ExceptionGroup）。"""

    def __init__(
        self,
        message: str,
        *,
        errors: Dict[str, BaseException],
        error_code: Optional[str] = "CONTROLLER_SHUTDOWN_PARTIAL_FAILURE",
    ) -> None:
        super().__init__(message, error_code=error_code)
        self.errors: Dict[str, BaseException] = dict(errors)
