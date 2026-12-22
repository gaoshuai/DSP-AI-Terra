from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import httpx

from core.models.base import BaseAIModel
from core.models.factory import ModelFactory
from core.models.media import (
    BoundedDecodeExecutor,
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    MediaPolicy,
    RequestMediaBudget,
    load_and_verify_image,
    validate_external_media_url,
)
from core.models.request import (
    normalize_stop_for_sampling,
    resolve_enable_thinking,
    validate_vlm_payload,
)
from core.types import Modality, ModelMetadata, ModelType, parse_strict_bool

if TYPE_CHECKING:
    from PIL import Image


@ModelFactory.register(ModelType.VLM)
class VisionLanguageModel(BaseAIModel):
    """
    通用视觉语言多模态模型（VLM）领域实现类：
    - 显式识别 qwen_vl / internvl / llava 家族，未知家族直接报错拒绝（T12）；
    - 未注入受控 video_loader 时禁用 video_url 且 input_modalities 不虚报视频能力（T09）；
    - 先完成全量结构校验，再通过有界解码器与请求级三单位预算安全加载媒体（T08 / T10 / T11）。
    """

    SUPPORTED_FAMILIES = frozenset({"qwen_vl", "internvl", "llava"})
    DEFAULT_MIN_PIXELS = 256 * 28 * 28
    DEFAULT_MAX_PIXELS = 1280 * 28 * 28
    MAX_IMAGES_PER_REQUEST = 16
    MAX_VIDEOS_PER_REQUEST = 2
    MAX_IMAGE_BYTES = DEFAULT_MAX_IMAGE_BYTES
    MAX_IMAGE_PIXELS = DEFAULT_MAX_IMAGE_PIXELS

    def __init__(
        self,
        metadata: ModelMetadata,
        *,
        video_loader: Optional[Callable[[str], Any]] = None,
        decode_executor: Optional[BoundedDecodeExecutor] = None,
    ) -> None:
        super().__init__(metadata)
        self._video_loader = video_loader
        self._decode_executor = decode_executor

    @property
    def supports_video(self) -> bool:
        return self._video_loader is not None

    @property
    def input_modalities(self) -> List[Modality]:
        if self.supports_video:
            return [Modality.TEXT, Modality.IMAGE, Modality.VIDEO]
        return [Modality.TEXT, Modality.IMAGE]

    @property
    def output_modalities(self) -> List[Modality]:
        return [Modality.TEXT]

    def media_policy(self) -> MediaPolicy:
        extra = self._metadata.extra_config
        return MediaPolicy(
            max_image_bytes=int(extra.get("max_image_bytes", self.MAX_IMAGE_BYTES)),
            max_image_pixels=int(extra.get("max_image_pixels", self.MAX_IMAGE_PIXELS)),
            max_request_compressed_bytes=int(
                extra.get(
                    "max_request_compressed_bytes",
                    MediaPolicy.max_request_compressed_bytes,
                )
            ),
            max_request_pixels=int(
                extra.get(
                    "max_request_pixels",
                    MediaPolicy.max_request_pixels,
                )
            ),
            max_request_decoded_bytes=int(
                extra.get(
                    "max_request_decoded_bytes",
                    MediaPolicy.max_request_decoded_bytes,
                )
            ),
            allow_http_urls=parse_strict_bool(
                extra.get("allow_http_urls", True),
                "allow_http_urls",
            ),
            timeout_seconds=float(extra.get("media_timeout_seconds", 15.0)),
        )

    def _default_enable_thinking(self) -> Optional[bool]:
        raw = self._metadata.extra_config.get("enable_thinking")
        if raw is None:
            return None
        return parse_strict_bool(raw, "enable_thinking")

    def validate_metadata(self) -> None:
        """校验 VLM 注册与部署时的元数据、模型家族及视觉配置参数。"""
        if not self._metadata.max_context_length or self._metadata.max_context_length <= 0:
            raise ValueError("VLM 模型必须配置有效的 max_context_length（如 32768）")

        family = self._detect_model_family()
        # 构造/注册期即校验媒体安全策略开关与预算类型，防止字符串布尔等配置错误延迟到请求期才暴露
        self.media_policy()
        self._default_enable_thinking()

        if family == "qwen_vl":
            min_px = self._metadata.extra_config.get("min_pixels", self.DEFAULT_MIN_PIXELS)
            max_px = self._metadata.extra_config.get("max_pixels", self.DEFAULT_MAX_PIXELS)
            if min_px > max_px:
                raise ValueError(
                    f"视觉分辨率配置冲突: min_pixels({min_px}) > max_pixels({max_px})"
                )

    def validate_inference_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """校验 OpenAI 兼容多模态请求合法性（先校验全部消息，后允许下载解码）。"""
        max_images_allowed = int(
            self._metadata.extra_config.get("max_images", self.MAX_IMAGES_PER_REQUEST)
        )
        max_videos_allowed = int(
            self._metadata.extra_config.get("max_videos", self.MAX_VIDEOS_PER_REQUEST)
        )
        validate_vlm_payload(
            payload,
            max_context_length=int(self._metadata.max_context_length or 0),
            max_images=max_images_allowed,
            allow_video=self.supports_video,
            max_videos=max_videos_allowed,
            default_enable_thinking=self._default_enable_thinking(),
        )
        return payload

    async def prepare_engine_input(
        self,
        raw_payload: Dict[str, Any],
        *,
        client: Optional[httpx.AsyncClient] = None,
    ) -> Dict[str, Any]:
        """将标准 OpenAI 多模态请求转换为底层引擎输入字典。"""
        # T08：全量结构与参数校验必须发生在任何媒体下载/解码之前
        self.validate_inference_payload(raw_payload)
        family = self._detect_model_family()
        policy = self.media_policy()
        budget = RequestMediaBudget(policy)

        prompt_parts: List[str] = []
        pil_images: List["Image.Image"] = []
        video_items: List[Any] = []

        try:
            for msg in raw_payload["messages"]:
                role = msg["role"].strip().lower()
                content = msg["content"]
                prompt_parts.append(self._format_role_prefix(family, role))

                if isinstance(content, str):
                    prompt_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        p_type = part["type"]
                        if p_type == "text":
                            prompt_parts.append(part["text"])
                        elif p_type == "image_url":
                            url = part["image_url"]["url"]
                            img = await self._load_and_verify_image(
                                url,
                                client=client,
                                policy=policy,
                                budget=budget,
                            )
                            pil_images.append(img)
                            prompt_parts.append(
                                self._get_image_placeholder(family, len(pil_images))
                            )
                        elif p_type == "video_url":
                            if self._video_loader is None:
                                raise ValueError(
                                    "当前模型未启用受控视频解码能力，拒绝 video_url 输入"
                                )
                            v_url = part["video_url"]["url"]
                            await self._validate_external_url(v_url)
                            decoded_video = self._video_loader(v_url)
                            if hasattr(decoded_video, "__await__"):
                                decoded_video = await decoded_video
                            video_items.append(decoded_video)
                            prompt_parts.append(self._get_video_placeholder(family))

                prompt_parts.append(self._format_role_suffix(family))
        except BaseException:
            # 失败或取消时释放已解码的图像句柄防止泄漏（T11）
            for opened_img in pil_images:
                try:
                    opened_img.close()
                except Exception:
                    pass
            raise

        enable_thinking = resolve_enable_thinking(
            raw_payload,
            default=self._default_enable_thinking(),
        )
        trigger, prefilled_think = self._format_assistant_trigger(
            family,
            enable_thinking=enable_thinking,
        )
        prompt_parts.append(trigger)

        multi_modal_data: Dict[str, Any] = {}
        if pil_images:
            multi_modal_data["image"] = pil_images
        if video_items:
            multi_modal_data["video"] = video_items

        temperature = raw_payload.get("temperature")
        top_p = raw_payload.get("top_p")
        max_tokens = raw_payload.get("max_tokens")
        stop = normalize_stop_for_sampling(
            raw_payload.get("stop"),
            self._get_stop_tokens(family),
        )

        max_ctx = int(self._metadata.max_context_length or 0)
        if family == "qwen_vl" and enable_thinking is True:
            default_temp = 0.6
            default_top_p = 0.95
            default_max_tokens = min(2048, max_ctx) if max_ctx > 0 else 2048
        else:
            default_temp = 0.2
            default_top_p = 0.9
            default_max_tokens = min(1024, max_ctx) if max_ctx > 0 else 1024

        return {
            "prompt": "".join(prompt_parts),
            "prefilled_think": prefilled_think,
            "multi_modal_data": multi_modal_data if multi_modal_data else None,
            "mm_processor_kwargs": self._get_mm_processor_kwargs(family, raw_payload),
            "sampling_params": {
                "temperature": default_temp if temperature is None else float(temperature),
                "top_p": default_top_p if top_p is None else float(top_p),
                "max_tokens": default_max_tokens if max_tokens is None else int(max_tokens),
                "stop": stop,
            },
        }

    # ---------------- 多模型家族占位符、处理器参数与对话模版适配 ----------------

    def _detect_model_family(self) -> str:
        """优先读取 extra_config['family']，否则按名称推断；未知家族拒绝静默回退（T12）。"""
        if "family" in self._metadata.extra_config and self._metadata.extra_config["family"] is not None:
            explicit = str(self._metadata.extra_config["family"]).strip().lower()
            if explicit not in self.SUPPORTED_FAMILIES:
                raise ValueError(
                    f"不支持的 VLM 模型家族 '{explicit}'，当前支持：{sorted(self.SUPPORTED_FAMILIES)}"
                )
            return explicit

        name_lower = self._metadata.name.lower()
        if "qwen" in name_lower:
            return "qwen_vl"
        if "internvl" in name_lower:
            return "internvl"
        if "llava" in name_lower:
            return "llava"

        raise ValueError(
            f"无法根据模型名称 '{self._metadata.name}' 识别 VLM 模型家族，"
            f"请在 extra_config['family'] 中显式指定：{sorted(self.SUPPORTED_FAMILIES)}"
        )

    def _get_mm_processor_kwargs(
        self,
        family: str,
        raw_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """按模型家族隔离处理器参数，未启用视频时不注入 fps。"""
        if family == "qwen_vl":
            kwargs: Dict[str, Any] = {
                "min_pixels": self._metadata.extra_config.get(
                    "min_pixels", self.DEFAULT_MIN_PIXELS
                ),
                "max_pixels": self._metadata.extra_config.get(
                    "max_pixels", self.DEFAULT_MAX_PIXELS
                ),
            }
            if self.supports_video:
                kwargs["fps"] = float(raw_payload.get("fps", 2.0))
            return kwargs
        if family == "internvl":
            return {
                "max_dynamic_patch": self._metadata.extra_config.get(
                    "max_dynamic_patch", 6
                ),
            }
        return {}

    def _get_image_placeholder(self, family: str, index: int) -> str:
        if family == "qwen_vl":
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if family == "internvl":
            return f"Image-{index}: <image>\n"
        return "<image>\n"

    def _get_video_placeholder(self, family: str) -> str:
        if family == "qwen_vl":
            return "<|vision_start|><|video_pad|><|vision_end|>"
        return "<video>\n"

    def _format_role_prefix(self, family: str, role: str) -> str:
        if family == "llava":
            if role == "system":
                return ""
            if role == "assistant":
                return "ASSISTANT: "
            return "USER: "
        return f"<|im_start|>{role}\n"

    def _format_role_suffix(self, family: str) -> str:
        if family == "llava":
            return "\n"
        return "<|im_end|>\n"

    def _format_assistant_trigger(
        self,
        family: str,
        *,
        enable_thinking: Optional[bool] = None,
    ) -> tuple[str, bool]:
        if family == "llava":
            return "ASSISTANT:", False
        if family == "qwen_vl":
            if enable_thinking is True:
                return "<|im_start|>assistant\n<think>\n", True
            if enable_thinking is False:
                return "<|im_start|>assistant\n<think>\n\n</think>\n\n", False
        return "<|im_start|>assistant\n", False

    def _get_stop_tokens(self, family: str) -> List[str]:
        if family == "llava":
            return ["</s>", "USER:"]
        if family == "internvl":
            return ["<|im_end|>", "</s>"]
        return ["<|im_end|>", "<|endoftext|>"]

    # ---------------- 安全媒体加载与异步 SSRF 防护（委托 core.models.media） ----------------

    async def _load_and_verify_image(
        self,
        url: str,
        *,
        client: Optional[httpx.AsyncClient] = None,
        policy: Optional[MediaPolicy] = None,
        budget: Optional[RequestMediaBudget] = None,
    ) -> "Image.Image":
        active_policy = policy or self.media_policy()
        return await load_and_verify_image(
            url,
            max_image_bytes=active_policy.max_image_bytes,
            max_image_pixels=active_policy.max_image_pixels,
            timeout_seconds=active_policy.timeout_seconds,
            allow_http_urls=active_policy.allow_http_urls,
            client=client,
            budget=budget,
            executor=self._decode_executor,
        )

    async def _validate_external_url(self, url: str) -> str:
        return await validate_external_media_url(url)
