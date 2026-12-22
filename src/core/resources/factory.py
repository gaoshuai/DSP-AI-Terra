"""ResourceManager 注册与创建工厂。

ResourceManagerFactory 负责：
1. 注册具体资源管理器类型；
2. 根据 provider_name 查找资源管理器类型；
3. 为每个 InferenceService 创建独立 ResourceManager；
4. 调用 ResourceManager 的静态配置校验。
"""

import copy
import inspect
from collections.abc import Callable, Mapping
from typing import Any, Dict, List, Optional, Type

from core.resources.base import BaseResourceManager
from core.types import ResourceRequirement


class ResourceManagerFactoryError(RuntimeError):
    """ResourceManagerFactory 基础异常。"""


class ResourceProviderNotRegisteredError(ResourceManagerFactoryError):
    """请求的资源 Provider 尚未注册。"""


class ResourceProviderAlreadyRegisteredError(ResourceManagerFactoryError):
    """资源 Provider 被重复注册。"""


class InvalidResourceManagerError(ResourceManagerFactoryError):
    """注册或创建的 ResourceManager 不合法。"""


class ResourceManagerFactory:
    """ResourceManager 类型注册与实例创建工厂。"""

    _registry: Dict[str, Type[BaseResourceManager]] = {}
    _aliases: Dict[str, str] = {
        "ray": "ray_serve",
    }
    _builtins_loaded: bool = False

    @classmethod
    def _ensure_builtins_loaded(cls) -> None:
        if cls._builtins_loaded and "ray_serve" in cls._registry:
            return
        cls._builtins_loaded = True
        try:
            from core.resources.ray_manager import RayResourceManager

            if "ray_serve" not in cls._registry:
                cls.register("ray_serve")(RayResourceManager)
        except Exception:
            cls._builtins_loaded = False
            raise

    @classmethod
    def _resolve_provider_name(cls, provider_name: str) -> str:
        normalized = cls._normalize_provider_name(provider_name)
        if normalized in cls._registry:
            return normalized
        return cls._aliases.get(normalized, normalized)

    @classmethod
    def register(
        cls,
        provider_name: str,
    ) -> Callable[[Type[BaseResourceManager]], Type[BaseResourceManager]]:
        """注册一个具体 ResourceManager 类型。"""
        normalized_name = cls._normalize_provider_name(provider_name)

        def decorator(
            manager_class: Type[BaseResourceManager],
        ) -> Type[BaseResourceManager]:
            cls._validate_manager_class(manager_class)

            registered_class = cls._registry.get(normalized_name)
            if registered_class is not None and registered_class is not manager_class:
                raise ResourceProviderAlreadyRegisteredError(
                    "资源 Provider 已经注册："
                    f"provider={normalized_name}, "
                    f"registered_class={registered_class.__module__}.{registered_class.__qualname__}, "
                    f"new_class={manager_class.__module__}.{manager_class.__qualname__}"
                )

            manager_class.provider_name = normalized_name
            cls._registry[normalized_name] = manager_class
            return manager_class

        return decorator

    @classmethod
    def create(
        cls,
        provider_name: str,
        resource_id: str,
        requirement: ResourceRequirement,
        options: Optional[Mapping[str, Any]] = None,
    ) -> BaseResourceManager:
        """创建一个独立的 ResourceManager 实例（不执行 allocate）。"""
        cls._ensure_builtins_loaded()

        resolved_provider = cls._resolve_provider_name(provider_name)
        normalized_resource_id = cls._normalize_resource_id(resource_id)

        if not isinstance(requirement, ResourceRequirement):
            raise TypeError(
                f"requirement 必须是 ResourceRequirement 实例，实际类型为 {type(requirement).__name__}"
            )

        manager_class = cls._registry.get(resolved_provider)
        if manager_class is None:
            registered_providers = cls.list_registered_providers()
            registered_text = (
                ", ".join(registered_providers) if registered_providers else "<empty>"
            )
            raise ResourceProviderNotRegisteredError(
                f"资源 Provider 尚未注册：provider={resolved_provider}, "
                f"registered=[{registered_text}]"
            )

        normalized_options = copy.deepcopy(dict(options or {}))

        try:
            manager = manager_class(
                resource_id=normalized_resource_id,
                requirement=requirement.model_copy(deep=True),
                options=normalized_options,
            )
        except Exception as exc:
            raise InvalidResourceManagerError(
                "ResourceManager 创建失败："
                f"provider={resolved_provider}, "
                f"resource_id={normalized_resource_id}, "
                f"manager_class={manager_class.__module__}.{manager_class.__qualname__}"
            ) from exc

        if not isinstance(manager, BaseResourceManager):
            raise InvalidResourceManagerError(
                f"ResourceManagerFactory 创建了非法对象：provider={resolved_provider}, "
                f"actual_type={type(manager).__name__}"
            )

        if manager.provider_name != resolved_provider:
            raise InvalidResourceManagerError(
                f"ResourceManager 的 provider_name 与注册名称不一致："
                f"registered={resolved_provider}, actual={manager.provider_name}"
            )

        try:
            manager.validate()
        except Exception as exc:
            raise InvalidResourceManagerError(
                f"ResourceManager 配置校验失败：provider={resolved_provider}, "
                f"resource_id={normalized_resource_id}"
            ) from exc

        return manager

    @classmethod
    def get_manager_class(cls, provider_name: str) -> Type[BaseResourceManager]:
        """获取 Provider 对应的 ResourceManager 类型。"""
        cls._ensure_builtins_loaded()
        resolved_name = cls._resolve_provider_name(provider_name)

        manager_class = cls._registry.get(resolved_name)
        if manager_class is None:
            raise ResourceProviderNotRegisteredError(
                f"资源 Provider 尚未注册：{resolved_name}"
            )
        return manager_class

    @classmethod
    def is_registered(cls, provider_name: str) -> bool:
        """判断 Provider 是否已经注册。"""
        cls._ensure_builtins_loaded()
        resolved_name = cls._resolve_provider_name(provider_name)
        return resolved_name in cls._registry

    @classmethod
    def list_registered_providers(cls) -> List[str]:
        """返回全部已注册 Provider 名称。"""
        cls._ensure_builtins_loaded()
        return sorted(cls._registry.keys())

    @classmethod
    def registered_count(cls) -> int:
        """返回已注册 Provider 数量。"""
        cls._ensure_builtins_loaded()
        return len(cls._registry)

    @staticmethod
    def _normalize_provider_name(provider_name: str) -> str:
        if not isinstance(provider_name, str):
            raise TypeError(
                f"provider_name 必须是字符串，实际类型为 {type(provider_name).__name__}"
            )
        normalized_name = provider_name.strip().lower()
        if not normalized_name:
            raise ValueError("provider_name 不能为空")
        return normalized_name

    @staticmethod
    def _normalize_resource_id(resource_id: str) -> str:
        if not isinstance(resource_id, str):
            raise TypeError(
                f"resource_id 必须是字符串，实际类型为 {type(resource_id).__name__}"
            )
        normalized_id = resource_id.strip()
        if not normalized_id:
            raise ValueError("resource_id 不能为空")
        return normalized_id

    @staticmethod
    def _validate_manager_class(manager_class: Type[BaseResourceManager]) -> None:
        if not inspect.isclass(manager_class):
            raise InvalidResourceManagerError(
                f"注册对象必须是类，实际类型为 {type(manager_class).__name__}"
            )
        if not issubclass(manager_class, BaseResourceManager):
            raise InvalidResourceManagerError(
                "ResourceManager 实现必须继承 BaseResourceManager："
                f"{manager_class.__module__}.{manager_class.__qualname__}"
            )
        if inspect.isabstract(manager_class):
            abstract_methods = sorted(manager_class.__abstractmethods__)
            raise InvalidResourceManagerError(
                "不能注册尚未实现全部抽象方法的 ResourceManager："
                f"class={manager_class.__module__}.{manager_class.__qualname__}, "
                f"abstract_methods={abstract_methods}"
            )
