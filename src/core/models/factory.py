import inspect
from typing import Callable, Dict, List, Type

from core.models.base import BaseAIModel
from core.types import ModelMetadata, ModelType


class ModelFactory:
    """模型注册与实例化工厂"""

    _registry: Dict[ModelType, Type[BaseAIModel]] = {}
    _builtins_loaded: bool = False

    @classmethod
    def _ensure_builtins_loaded(cls) -> None:
        if (
            cls._builtins_loaded
            and ModelType.LLM in cls._registry
            and ModelType.VLM in cls._registry
            and ModelType.OBJECT_DETECTION in cls._registry
            and ModelType.SEGMENTATION in cls._registry
        ):
            return
        cls._builtins_loaded = True
        try:
            from core.models.llm import LLMModel
            from core.models.object_detection import ObjectDetectionModel
            from core.models.segmentation import SegmentationModel
            from core.models.vlm import VisionLanguageModel

            if ModelType.LLM not in cls._registry:
                cls.register(ModelType.LLM)(LLMModel)
            if ModelType.VLM not in cls._registry:
                cls.register(ModelType.VLM)(VisionLanguageModel)
            if ModelType.OBJECT_DETECTION not in cls._registry:
                cls.register(ModelType.OBJECT_DETECTION)(ObjectDetectionModel)
            if ModelType.SEGMENTATION not in cls._registry:
                cls.register(ModelType.SEGMENTATION)(SegmentationModel)
        except Exception:
            cls._builtins_loaded = False
            raise

    @classmethod
    def register(
        cls,
        model_type: ModelType,
    ) -> Callable[[Type[BaseAIModel]], Type[BaseAIModel]]:
        def decorator(subclass: Type[BaseAIModel]) -> Type[BaseAIModel]:
            cls._validate_model_class(subclass)

            existing = cls._registry.get(model_type)
            if existing is not None and existing is not subclass:
                raise ValueError(
                    f"模型类型 {model_type.value} 已注册，禁止重复覆盖"
                )

            subclass.model_type = model_type
            cls._registry[model_type] = subclass
            return subclass

        return decorator

    @classmethod
    def create(cls, metadata: ModelMetadata) -> BaseAIModel:
        cls._ensure_builtins_loaded()

        if not isinstance(metadata, ModelMetadata):
            raise TypeError(
                f"metadata 必须是 ModelMetadata 实例，实际类型为 {type(metadata).__name__}"
            )

        model_cls = cls._registry.get(metadata.model_type)
        if not model_cls:
            raise ValueError(
                f"平台暂不支持的模型类型: {metadata.model_type}"
            )

        instance = model_cls(metadata.model_copy(deep=True))
        instance.validate_metadata()
        return instance

    @classmethod
    def list_registered_models(cls) -> List[str]:
        cls._ensure_builtins_loaded()
        return sorted(m.value for m in cls._registry.keys())

    @staticmethod
    def _validate_model_class(model_class: Type[BaseAIModel]) -> None:
        if not inspect.isclass(model_class):
            raise TypeError(
                f"注册对象必须是类，实际类型为 {type(model_class).__name__}"
            )
        if not issubclass(model_class, BaseAIModel):
            raise TypeError(
                f"模型实现必须继承 BaseAIModel: {model_class.__qualname__}"
            )
        if inspect.isabstract(model_class):
            abstract_methods = sorted(model_class.__abstractmethods__)
            raise TypeError(
                f"不能注册尚未实现全部抽象方法的模型类 "
                f"{model_class.__qualname__}: {abstract_methods}"
            )
