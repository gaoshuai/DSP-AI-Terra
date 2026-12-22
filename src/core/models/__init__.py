"""模型领域抽象与内置模型注册导出。"""

from core.models.artifacts import (
    ResolvedModelArtifact,
    resolve_model_artifact,
)
from core.models.base import BaseAIModel
from core.models.factory import ModelFactory
from core.models.llm import LLMModel
from core.models.media import (
    BoundedDecodeExecutor,
    MediaPolicy,
    RequestMediaBudget,
    decode_and_verify_image_bytes,
    get_default_decode_executor,
    load_and_verify_image,
    validate_external_media_url,
)
from core.models.object_detection import ObjectDetectionModel
from core.models.request import (
    ALLOWED_CHAT_ROLES,
    resolve_enable_thinking,
    validate_llm_payload,
    validate_sampling_params,
    validate_vlm_payload,
)
from core.models.vlm import VisionLanguageModel
from core.types import ModelType


def register_builtin_models() -> None:
    """幂等确保内置模型已注册到 ModelFactory（支持清空注册表后恢复，T12）。"""
    if ModelFactory._registry.get(ModelType.LLM) is not LLMModel:
        ModelFactory.register(ModelType.LLM)(LLMModel)
    if ModelFactory._registry.get(ModelType.VLM) is not VisionLanguageModel:
        ModelFactory.register(ModelType.VLM)(VisionLanguageModel)
    if ModelFactory._registry.get(ModelType.OBJECT_DETECTION) is not ObjectDetectionModel:
        ModelFactory.register(ModelType.OBJECT_DETECTION)(ObjectDetectionModel)
    ModelFactory._builtins_loaded = True


__all__ = [
    "ALLOWED_CHAT_ROLES",
    "BaseAIModel",
    "BoundedDecodeExecutor",
    "LLMModel",
    "MediaPolicy",
    "ModelFactory",
    "ObjectDetectionModel",
    "RequestMediaBudget",
    "ResolvedModelArtifact",
    "VisionLanguageModel",
    "decode_and_verify_image_bytes",
    "get_default_decode_executor",
    "load_and_verify_image",
    "register_builtin_models",
    "resolve_enable_thinking",
    "resolve_model_artifact",
    "validate_external_media_url",
    "validate_llm_payload",
    "validate_sampling_params",
    "validate_vlm_payload",
]
