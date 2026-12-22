"""统一的 LLM / VLM 推理请求结构与参数严格校验器（T08 / T09）。

保证在触发任何媒体下载、图像解码或后端引擎生成之前，一次性拒绝非法结构与越界参数。
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

ALLOWED_CHAT_ROLES = frozenset({"system", "user", "assistant"})


def _validate_finite_float(
    value: Any,
    field_name: str,
    *,
    min_value: Optional[float] = None,
    min_exclusive: bool = False,
    max_value: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name}({value!r}) 必须是数值类型，不能为布尔值或非数字")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name}({value!r}) 必须是有限数值")
    if min_value is not None:
        if min_exclusive and not (numeric > min_value):
            raise ValueError(f"{field_name}({numeric}) 必须大于 {min_value}")
        if not min_exclusive and not (numeric >= min_value):
            raise ValueError(f"{field_name}({numeric}) 必须大于等于 {min_value}")
    if max_value is not None and not (numeric <= max_value):
        raise ValueError(f"{field_name}({numeric}) 必须小于等于 {max_value}")
    return numeric


def _validate_role(role: Any) -> str:
    if not isinstance(role, str) or not role.strip():
        raise ValueError(f"消息 role({role!r}) 必须是非空字符串")
    normalized = role.strip().lower()
    if normalized not in ALLOWED_CHAT_ROLES:
        raise ValueError(
            f"不支持的消息 role '{role}'，当前仅支持 {sorted(ALLOWED_CHAT_ROLES)}"
        )
    return normalized


def resolve_enable_thinking(
    payload: Dict[str, Any],
    *,
    default: Optional[bool] = None,
) -> Optional[bool]:
    """解析并校验请求级 enable_thinking / chat_template_kwargs.enable_thinking 开关。"""
    top_level = payload.get("enable_thinking")
    if top_level is not None and not isinstance(top_level, bool):
        raise ValueError(
            f"enable_thinking({top_level!r}) 必须是布尔值 (true / false)"
        )

    nested_val: Optional[bool] = None
    tpl_kwargs = payload.get("chat_template_kwargs")
    if tpl_kwargs is not None:
        if not isinstance(tpl_kwargs, dict):
            raise ValueError("chat_template_kwargs 必须是字典")
        if "enable_thinking" in tpl_kwargs and tpl_kwargs["enable_thinking"] is not None:
            raw_nested = tpl_kwargs["enable_thinking"]
            if not isinstance(raw_nested, bool):
                raise ValueError(
                    f"chat_template_kwargs.enable_thinking({raw_nested!r}) 必须是布尔值 (true / false)"
                )
            nested_val = raw_nested

    if top_level is not None and nested_val is not None and top_level != nested_val:
        raise ValueError(
            f"思考模式配置冲突：enable_thinking={top_level} "
            f"与 chat_template_kwargs.enable_thinking={nested_val} 不一致"
        )

    if top_level is not None:
        return top_level
    if nested_val is not None:
        return nested_val
    return default


def validate_sampling_params(
    payload: Dict[str, Any],
    *,
    max_context_length: int,
    default_max_tokens: int,
) -> None:
    """校验通用采样参数（拒绝布尔伪装数字、非有限值与越界值，保留显式空 stop 列表语义）。"""
    resolve_enable_thinking(payload)

    max_tokens = payload.get("max_tokens", default_max_tokens)
    if max_tokens is None:
        max_tokens = default_max_tokens
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError(f"请求 max_tokens({max_tokens!r}) 必须是大于等于 1 的整数")
    if max_tokens > max_context_length:
        raise ValueError(
            f"请求 max_tokens({max_tokens}) 超出模型最大上下文限制({max_context_length})"
        )

    temperature = payload.get("temperature")
    if temperature is not None:
        _validate_finite_float(
            temperature,
            "temperature",
            min_value=0.0,
            max_value=2.0,
        )

    top_p = payload.get("top_p")
    if top_p is not None:
        _validate_finite_float(
            top_p,
            "top_p",
            min_value=0.0,
            min_exclusive=True,
            max_value=1.0,
        )

    stop = payload.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            if not stop:
                raise ValueError("stop 字符串不能为空")
        elif isinstance(stop, list):
            # 保留显式空列表 []（表示不附带默认停止词）
            if len(stop) > 4:
                raise ValueError("stop 列表最多包含 4 个停止词")
            for item in stop:
                if not isinstance(item, str) or not item:
                    raise ValueError("stop 列表元素必须是非空字符串")
        else:
            raise ValueError("stop 必须是非空字符串或字符串列表")


def validate_llm_payload(
    payload: Dict[str, Any],
    *,
    max_context_length: int,
    default_enable_thinking: Optional[bool] = None,
) -> Dict[str, Any]:
    """严格校验纯文本 LLM 请求负载。"""
    if not isinstance(payload, dict):
        raise ValueError("推理请求 payload 必须是字典")

    has_messages = "messages" in payload and payload["messages"] is not None
    has_prompt = "prompt" in payload and payload["prompt"] is not None

    if not has_messages and not has_prompt:
        raise ValueError("LLM 推理请求必须包含 messages 或 prompt")

    if has_messages:
        messages = payload["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("LLM 推理请求的 messages 必须是非空列表")
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                raise ValueError(f"messages[{idx}] 必须是字典")
            if "role" not in msg or "content" not in msg:
                raise ValueError(f"messages[{idx}] 必须包含 role 与 content 字段")
            _validate_role(msg["role"])
            if not isinstance(msg["content"], str):
                raise ValueError(f"纯文本 LLM 的 messages[{idx}].content 必须是字符串")

    if has_prompt:
        prompt = payload["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("LLM 推理请求的 prompt 必须是非空字符串")

    thinking = resolve_enable_thinking(payload, default=default_enable_thinking)
    target_default_tokens = 2048 if thinking is True else 512
    effective_default_tokens = (
        min(target_default_tokens, max_context_length)
        if max_context_length > 0
        else target_default_tokens
    )
    validate_sampling_params(
        payload,
        max_context_length=max_context_length,
        default_max_tokens=effective_default_tokens,
    )
    return payload


def validate_vlm_payload(
    payload: Dict[str, Any],
    *,
    max_context_length: int,
    max_images: int,
    allow_video: bool = False,
    max_videos: int = 0,
    default_enable_thinking: Optional[bool] = None,
) -> Tuple[int, int]:
    """严格校验多模态 VLM 请求负载，返回 (image_count, video_count)。

    所有结构、类型、URL 嵌套与数量检查在任何下载/解码之前完成（T08 / T09）。
    """
    if not isinstance(payload, dict):
        raise ValueError("推理请求 payload 必须是字典")

    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise ValueError("VLM 推理请求必须包含非空的 messages 列表")

    thinking = resolve_enable_thinking(payload, default=default_enable_thinking)
    target_default_tokens = 2048 if thinking is True else 1024
    effective_default_tokens = (
        min(target_default_tokens, max_context_length)
        if max_context_length > 0
        else target_default_tokens
    )
    validate_sampling_params(
        payload,
        max_context_length=max_context_length,
        default_max_tokens=effective_default_tokens,
    )

    # T08 & T09：fps 仅在视频能力启用时才允许传入
    if "fps" in payload and payload["fps"] is not None:
        if not allow_video:
            raise ValueError("当前模型未启用受控视频解码能力，不支持传入 fps 参数")
        _validate_finite_float(
            payload["fps"],
            "fps",
            min_value=0.0,
            min_exclusive=True,
            max_value=60.0,
        )

    image_count = 0
    video_count = 0

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] 必须是字典")
        if "role" not in msg or "content" not in msg:
            raise ValueError(f"messages[{idx}] 必须包含 role 与 content 字段")
        _validate_role(msg["role"])

        content = msg["content"]
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or len(content) == 0:
            raise ValueError(
                f"VLM 的 messages[{idx}].content 必须是字符串或非空内容块列表，"
                f"实际类型为 {type(content).__name__}"
            )

        for part_idx, part in enumerate(content):
            if not isinstance(part, dict):
                raise ValueError(
                    f"messages[{idx}].content[{part_idx}] 必须是字典"
                )
            p_type = part.get("type")
            if p_type == "text":
                if not isinstance(part.get("text"), str):
                    raise ValueError(
                        f"messages[{idx}].content[{part_idx}].text 必须是字符串"
                    )
            elif p_type == "image_url":
                img_obj = part.get("image_url")
                if not isinstance(img_obj, dict):
                    raise ValueError(
                        f"messages[{idx}].content[{part_idx}].image_url 必须是字典"
                    )
                url = img_obj.get("url")
                if not isinstance(url, str) or not url.strip():
                    raise ValueError(
                        f"messages[{idx}].content[{part_idx}].image_url.url 必须是非空字符串"
                    )
                image_count += 1
            elif p_type == "video_url":
                if not allow_video:
                    raise ValueError(
                        "当前模型未启用受控视频解码能力，拒绝 video_url 输入"
                    )
                vid_obj = part.get("video_url")
                if not isinstance(vid_obj, dict):
                    raise ValueError(
                        f"messages[{idx}].content[{part_idx}].video_url 必须是字典"
                    )
                v_url = vid_obj.get("url")
                if not isinstance(v_url, str) or not v_url.strip():
                    raise ValueError(
                        f"messages[{idx}].content[{part_idx}].video_url.url 必须是非空字符串"
                    )
                video_count += 1
            else:
                raise ValueError(f"不支持的多模态消息片段类型: {p_type!r}")

    if image_count > max_images:
        raise ValueError(
            f"单次请求图像数量({image_count})超出上限({max_images})"
        )

    if allow_video and video_count > max_videos:
        raise ValueError(
            f"单次请求视频数量({video_count})超出上限({max_videos})"
        )

    return image_count, video_count


def normalize_stop_for_sampling(
    stop: Any,
    default_stops: Optional[Sequence[str]],
) -> Optional[List[str]]:
    """保留显式空列表 []（不附加默认 stop），仅在 stop 为 None 时使用默认停止词。"""
    if stop is None:
        return list(default_stops) if default_stops else None
    if isinstance(stop, str):
        return [stop]
    if isinstance(stop, list):
        return list(stop) if stop else None
    raise ValueError(f"非法的 stop 参数: {stop!r}")
