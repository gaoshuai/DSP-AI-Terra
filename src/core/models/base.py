from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List

from core.types import Modality, ModelMetadata, ModelType


class BaseAIModel(ABC):
    """所有多模态 AI 模型的抽象基类"""

    model_type: ClassVar[ModelType]

    def __init__(self, metadata: ModelMetadata) -> None:
        self._metadata = metadata.model_copy(deep=True)

    @property
    def metadata(self) -> ModelMetadata:
        """返回模型元数据只读视图副本（防止运行期绕过校验直接篡改，T18）。"""
        return self._metadata.model_copy(deep=True)

    @property
    @abstractmethod
    def input_modalities(self) -> List[Modality]:
        """声明当前实际启用的输入模态"""
        ...

    @property
    @abstractmethod
    def output_modalities(self) -> List[Modality]:
        """声明支持的输出模态"""
        ...

    @abstractmethod
    def validate_metadata(self) -> None:
        """校验模型注册时的元数据合法性"""
        ...

    @abstractmethod
    def validate_inference_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """校验并标准化推理请求入参"""
        ...

    async def prepare_engine_input(self, raw_payload: Dict[str, Any]) -> Dict[str, Any]:
        """将外部推理请求标准化为底层推理引擎输入字典。"""
        validated = self.validate_inference_payload(raw_payload)
        prompt = validated.get("prompt")
        if prompt is None and "messages" in validated:
            prompt = "".join(
                f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n"
                for m in validated["messages"]
            ) + "<|im_start|>assistant\n"
        return {
            "prompt": prompt or "",
            "sampling_params": {
                "temperature": validated.get("temperature"),
                "top_p": validated.get("top_p"),
                "max_tokens": validated.get("max_tokens"),
                "stop": validated.get("stop"),
            },
        }

    def check_engine_compatibility(self, engine_name: str) -> bool:
        """校验指定推理引擎是否与当前模型兼容（忽略大小写与首尾空白）"""
        normalized = engine_name.strip().lower()
        supported = {
            item.strip().lower()
            for item in self._metadata.supported_engines
        }
        return normalized in supported
