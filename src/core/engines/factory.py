"""推理引擎注册与实例化工厂（F07）。"""

import copy
import inspect
from typing import Any, Callable, Dict, List, Sequence, Type, Union

from core.engines.base import BaseInferenceEngine
from core.models.base import BaseAIModel
from core.resources.base import BaseResourceManager, ResourceExecutionContext
from core.types import ModelType


class EngineFactory:
    """推理引擎注册与实例化工厂。"""

    _registry: Dict[str, Type[BaseInferenceEngine]] = {}
    _builtins_loaded: bool = False

    @classmethod
    def _ensure_builtins_loaded(cls) -> None:
        if cls._builtins_loaded and {"vllm", "yolo", "sam", "grounding_dino", "wevisone", "unet"} <= cls._registry.keys():
            return
        cls._builtins_loaded = True
        try:
            from core.engines.object_detection_engine import (
                GroundingDINOEngine, SAMEngine, WeVisOneEngine, YOLOEngine,
            )
            from core.engines.vllm_engine import VLLMEngine
            from core.engines.segmentation_engine import UNetEngine

            if "vllm" not in cls._registry:
                cls.register("vllm", [ModelType.LLM, ModelType.VLM])(VLLMEngine)
            if "unet" not in cls._registry:
                cls.register("unet", [ModelType.SEGMENTATION])(UNetEngine)
            for name, engine in (
                ("yolo", YOLOEngine), ("sam", SAMEngine),
                ("grounding_dino", GroundingDINOEngine), ("wevisone", WeVisOneEngine),
            ):
                if name not in cls._registry:
                    cls.register(name, [ModelType.OBJECT_DETECTION])(engine)
        except Exception:
            cls._builtins_loaded = False
            raise

    @classmethod
    def register(
        cls,
        engine_name: str,
        supported_types: Sequence[ModelType],
    ) -> Callable[[Type[BaseInferenceEngine]], Type[BaseInferenceEngine]]:
        if not isinstance(engine_name, str) or not engine_name.strip():
            raise ValueError("engine_name 不能为空")
        normalized_name = engine_name.strip().lower()

        def decorator(
            subclass: Type[BaseInferenceEngine],
        ) -> Type[BaseInferenceEngine]:
            cls._validate_engine_class(subclass)

            existing = cls._registry.get(normalized_name)
            if existing is not None and existing is not subclass:
                raise ValueError(f"推理引擎已注册：{normalized_name}")

            subclass.engine_name = normalized_name
            subclass.supported_model_types = tuple(supported_types)

            cls._registry[normalized_name] = subclass
            return subclass

        return decorator

    @classmethod
    def validate_compatibility(
        cls,
        engine_name: str,
        model: BaseAIModel,
    ) -> None:
        cls._ensure_builtins_loaded()
        normalized_name = engine_name.strip().lower()

        engine_class = cls._registry.get(normalized_name)
        if engine_class is None:
            raise ValueError(f"未注册的推理引擎：{normalized_name}")

        if model.metadata.model_type not in engine_class.supported_model_types:
            raise ValueError(
                f"推理引擎 [{normalized_name}] 不支持模型类型 "
                f"[{model.metadata.model_type.value}]"
            )

        if not model.check_engine_compatibility(normalized_name):
            raise ValueError(
                f"模型 [{model.metadata.name}:{model.metadata.version}] "
                f"未声明支持引擎 [{normalized_name}]"
            )

    @classmethod
    def create(
        cls,
        engine_name: str,
        model: BaseAIModel,
        execution_context: Union[ResourceExecutionContext, BaseResourceManager],
        runtime_params: Dict[str, Any],
    ) -> BaseInferenceEngine:
        """创建仅持有 Model 和只读 ResourceExecutionContext 的未加载 Engine 实例并执行静态校验（F07）。"""
        cls._ensure_builtins_loaded()

        if not isinstance(model, BaseAIModel):
            raise TypeError(
                f"model 必须是 BaseAIModel 实例，实际类型为 {type(model).__name__}"
            )

        if isinstance(execution_context, BaseResourceManager):
            resolved_context = execution_context.execution_context()
        elif isinstance(execution_context, ResourceExecutionContext):
            resolved_context = execution_context
        else:
            raise TypeError(
                "execution_context 必须是 ResourceExecutionContext 或 BaseResourceManager 实例，"
                f"实际类型为 {type(execution_context).__name__}"
            )

        normalized_name = engine_name.strip().lower()
        cls.validate_compatibility(engine_name=normalized_name, model=model)

        engine_class = cls._registry[normalized_name]
        engine = engine_class(
            model,
            resolved_context,
            copy.deepcopy(dict(runtime_params)),
        )
        engine.validate_runtime_params()
        return engine

    @classmethod
    def list_registered_engines(cls) -> List[str]:
        cls._ensure_builtins_loaded()
        return sorted(cls._registry.keys())

    @staticmethod
    def _validate_engine_class(engine_class: Type[BaseInferenceEngine]) -> None:
        if not inspect.isclass(engine_class):
            raise TypeError(
                f"注册对象必须是类，实际类型为 {type(engine_class).__name__}"
            )
        if not issubclass(engine_class, BaseInferenceEngine):
            raise TypeError(
                f"推理引擎必须继承 BaseInferenceEngine: {engine_class.__qualname__}"
            )
        if inspect.isabstract(engine_class):
            abstract_methods = sorted(engine_class.__abstractmethods__)
            raise TypeError(
                f"不能注册尚未实现全部抽象方法的推理引擎 "
                f"{engine_class.__qualname__}: {abstract_methods}"
            )
