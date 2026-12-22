from typing import Any, Dict, List, Optional

from core.models.base import BaseAIModel
from core.models.factory import ModelFactory
from core.models.request import (
    normalize_stop_for_sampling,
    resolve_enable_thinking,
    validate_llm_payload,
)
from core.types import Modality, ModelType, parse_strict_bool


@ModelFactory.register(ModelType.LLM)
class LLMModel(BaseAIModel):
    """纯文本大语言模型（LLM）领域实现类。"""

    DEFAULT_STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]

    @property
    def input_modalities(self) -> List[Modality]:
        return [Modality.TEXT]

    @property
    def output_modalities(self) -> List[Modality]:
        return [Modality.TEXT]

    def _default_enable_thinking(self) -> Optional[bool]:
        raw = self._metadata.extra_config.get("enable_thinking")
        if raw is None:
            return None
        return parse_strict_bool(raw, "enable_thinking")

    def validate_metadata(self) -> None:
        if not self._metadata.max_context_length or self._metadata.max_context_length <= 0:
            raise ValueError("LLM 模型必须配置有效的 max_context_length")
        self._default_enable_thinking()

    def validate_inference_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return validate_llm_payload(
            payload,
            max_context_length=int(self._metadata.max_context_length or 0),
            default_enable_thinking=self._default_enable_thinking(),
        )

    async def prepare_engine_input(self, raw_payload: Dict[str, Any]) -> Dict[str, Any]:
        """将 prompt 或 OpenAI messages 对话列表转换为标准引擎输入，避免直接 str(messages)。"""
        validated = self.validate_inference_payload(raw_payload)
        enable_thinking = resolve_enable_thinking(
            validated,
            default=self._default_enable_thinking(),
        )

        prompt = validated.get("prompt")
        used_chat_template = False
        prefilled_think = False
        if prompt is None:
            used_chat_template = True
            prompt, prefilled_think = self._format_messages(
                validated["messages"],
                enable_thinking=enable_thinking,
            )

        temperature = validated.get("temperature")
        top_p = validated.get("top_p")
        max_tokens = validated.get("max_tokens")
        stop = normalize_stop_for_sampling(
            validated.get("stop"),
            self.DEFAULT_STOP_TOKENS if used_chat_template else None,
        )

        max_ctx = int(self._metadata.max_context_length or 0)
        if enable_thinking is True:
            default_temp = 0.6
            default_top_p = 0.95
            default_max_tokens = min(2048, max_ctx) if max_ctx > 0 else 2048
        else:
            default_temp = 0.7
            default_top_p = 0.95
            default_max_tokens = min(512, max_ctx) if max_ctx > 0 else 512

        return {
            "prompt": prompt,
            "messages": validated.get("messages"),
            "prefilled_think": prefilled_think,
            "sampling_params": {
                "temperature": default_temp if temperature is None else float(temperature),
                "top_p": default_top_p if top_p is None else float(top_p),
                "max_tokens": default_max_tokens if max_tokens is None else int(max_tokens),
                "stop": stop,
            },
        }

    def _format_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        enable_thinking: Optional[bool] = None,
    ) -> tuple[str, bool]:
        template_fmt = str(
            self._metadata.extra_config.get("chat_template_format", "chatml")
        ).strip().lower()

        if template_fmt == "plain":
            parts = [
                f"{msg['role'].strip().capitalize()}: {msg['content']}\n"
                for msg in messages
            ]
            parts.append("Assistant: ")
            return "".join(parts), False

        # 默认采用通用 ChatML 格式（适配 Qwen / Yi / InternLM 等主流开源模型）
        parts = [
            f"<|im_start|>{msg['role'].strip().lower()}\n{msg['content']}<|im_end|>\n"
            for msg in messages
        ]
        if enable_thinking is True:
            parts.append("<|im_start|>assistant\n<think>\n")
            return "".join(parts), True
        if enable_thinking is False:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            return "".join(parts), False
        parts.append("<|im_start|>assistant\n")
        return "".join(parts), False
