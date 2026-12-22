"""推理引擎抽象与内置引擎注册导出。"""

from core.engines.base import BaseInferenceEngine, EngineNotReadyError
from core.engines.factory import EngineFactory
from core.engines.vllm_engine import VLLMEngine, VLLMEngineRuntimeParams
from core.types import ModelType


def register_builtin_engines() -> None:
    """幂等确保内置推理引擎已注册到 EngineFactory（支持清空注册表后恢复，T12）。"""
    if EngineFactory._registry.get("vllm") is not VLLMEngine:
        EngineFactory.register("vllm", [ModelType.LLM, ModelType.VLM])(VLLMEngine)
    EngineFactory._builtins_loaded = True


__all__ = [
    "BaseInferenceEngine",
    "EngineFactory",
    "EngineNotReadyError",
    "VLLMEngine",
    "VLLMEngineRuntimeParams",
    "register_builtin_engines",
]
